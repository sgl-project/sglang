# SPDX-License-Identifier: Apache-2.0
"""Fused BF16x3 linear projection with optional sigmoid epilogue for FP32 gates.

Computes ``y = x.float() @ w.T`` (or ``sigmoid(x.float() @ w.T)``) from BF16
activations ``x`` ``[M, K]`` and a pre-split 3-term BF16 representation
``w3 = prepare_magi2_bf16x3_weight(w)`` ``[3, N_pad, K]`` where
``w3[0] + w3[1] + w3[2] == w`` to FP32 24-bit mantissa precision.

Accumulating ``lo -> mid -> hi`` on BF16 tensor/MFMA cores in FP32 avoids
materializing ``x.float()`` (saving ~1.93 GiB at 30 s MAGI-2 ``M=84k, K=6144``)
and replaces FP32 SGEMM + separate sigmoid with a single BF16 MFMA pass.

Contract & coverage:
- Inputs: 2D CUDA/HIP BF16 ``x`` ``[M, K]`` with ``K > 0``, ``K % 64 == 0``,
  contiguous last dim; contiguous 3D BF16 ``w3`` ``[3, N_pad, K]`` on the same
  device with power-of-two ``N_pad`` in ``[16, 64]`` and ``1 <= out_features <= N_pad``.
- Output: 2D FP32 ``[M, out_features]`` (optionally written directly into a
  preallocated ``out`` slice for zero-copy multi-modality projections).
- Numerical contract: within ``~3e-6`` max abs error of FP32 ``F.linear(x.float(), w)``
  (plus ``.sigmoid()``); bitwise deterministic (one CTA per M-tile, no atomics).
  Verified on AMD MI355X (``gfx950``) across MAGI-2 shapes ``K=6144, N in {48, 64},
  M in [1, 84000]``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.platform import is_gfx950_device, is_hip


def prepare_magi2_bf16x3_weight(weight: torch.Tensor) -> torch.Tensor:
    """Split FP32 weight ``[N, K]`` (or ``[G, N, K]``) into BF16x3 padded along ``N``.

    Returns contiguous BF16 ``[3, N_pad, K]`` for 2D ``[N, K]`` input or
    ``[G, 3, N_pad, K]`` for 3D ``[G, N, K]`` input, where
    ``N_pad = max(16, next_power_of_2(N))``.
    """
    from sglang.kernels.ops.diffusion import magi2_split_bf16x3

    if weight.ndim not in (2, 3):
        raise ValueError(
            f"prepare_magi2_bf16x3_weight expects 2D or 3D weight, got {tuple(weight.shape)}"
        )
    n = weight.shape[-2]
    if not (1 <= n <= 64):
        raise ValueError(
            f"prepare_magi2_bf16x3_weight supports 1 <= N <= 64, got N={n}"
        )
    n_pad = max(16, triton.next_power_of_2(n))
    w_fp32 = weight.detach().float()
    if n_pad != n:
        w_fp32 = F.pad(w_fp32, (0, 0, 0, n_pad - n))
    if w_fp32.ndim == 2:
        return magi2_split_bf16x3(w_fp32)
    return torch.stack(
        [magi2_split_bf16x3(w_fp32[g]) for g in range(w_fp32.shape[0])], dim=0
    ).contiguous()


@triton.jit(do_not_specialize=["M"])
def _magi2_bf16x3_linear_kernel(
    x_ptr,
    w3_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_w3,
    stride_wn,
    stride_om,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_N: tl.constexpr,
    APPLY_SIGMOID: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = tl.arange(0, BN).to(tl.int64)
    offs_k = tl.arange(0, BK).to(tl.int64)
    m_mask = offs_m < M
    stride_xm64 = stride_xm.to(tl.int64)
    stride_w3_64 = stride_w3.to(tl.int64)
    stride_wn64 = stride_wn.to(tl.int64)
    stride_om64 = stride_om.to(tl.int64)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + offs_k
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm64 + k_idx[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        w_off = offs_n[:, None] * stride_wn64 + k_idx[None, :]
        # Accumulate smallest residual first (lo -> mid -> hi) so lower mantissa
        # bits survive addition into the FP32 accumulator.
        w_lo = tl.load(w3_ptr + 2 * stride_w3_64 + w_off)
        w_mid = tl.load(w3_ptr + stride_w3_64 + w_off)
        w_hi = tl.load(w3_ptr + w_off)
        acc = tl.dot(x_tile, tl.trans(w_lo), acc=acc)
        acc = tl.dot(x_tile, tl.trans(w_mid), acc=acc)
        acc = tl.dot(x_tile, tl.trans(w_hi), acc=acc)

    if APPLY_SIGMOID:
        acc = tl.sigmoid(acc)

    out_ptrs = out_ptr + offs_m[:, None] * stride_om64 + offs_n[None, :]
    if EVEN_N:
        tl.store(out_ptrs, acc, mask=m_mask[:, None])
    else:
        tl.store(out_ptrs, acc, mask=m_mask[:, None] & (offs_n[None, :] < N))


def magi2_bf16x3_linear(
    x: torch.Tensor,
    w3: torch.Tensor,
    *,
    out_features: int,
    apply_sigmoid: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused BF16x3 linear ``x @ w.T`` (+ optional sigmoid) in FP32 precision.

    Args:
        x: 2D CUDA/HIP BF16 activations ``[M, K]`` with ``K > 0``, ``K % 64 == 0``.
        w3: Contiguous 3D BF16 weight split ``[3, N_pad, K]`` from
            ``prepare_magi2_bf16x3_weight``.
        out_features: Unpadded output column count ``N`` (``1 <= N <= N_pad``).
        apply_sigmoid: If True, apply ``sigmoid`` in registers before storing.
        out: Optional preallocated FP32 ``[M, N]`` destination tensor.
    """
    if not (
        x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and w3.is_cuda
        and w3.ndim == 3
        and w3.shape[0] == 3
        and w3.dtype == torch.bfloat16
        and x.device == w3.device
    ):
        raise ValueError(
            f"magi2_bf16x3_linear requires 2D CUDA/HIP BF16 x and 3D BF16 w3 on the "
            f"same device, got x=({x.dtype}, {tuple(x.shape)}, {x.device}) "
            f"w3=({w3.dtype}, {tuple(w3.shape)}, {w3.device})"
        )
    m, k = x.shape
    n_pad = w3.shape[1]
    if k <= 0 or k % 64 != 0 or w3.shape[2] != k:
        raise ValueError(
            f"magi2_bf16x3_linear requires K > 0, K % 64 == 0 and matching w3.shape[2], "
            f"got K={k}, w3.shape={tuple(w3.shape)}"
        )
    if (
        n_pad < 16
        or n_pad > 64
        or (n_pad & (n_pad - 1)) != 0
        or not (1 <= out_features <= n_pad)
    ):
        raise ValueError(
            f"magi2_bf16x3_linear requires power-of-two N_pad in [16, 64] and "
            f"1 <= out_features <= N_pad, got out_features={out_features}, N_pad={n_pad}"
        )

    if out is None:
        dst = torch.empty((m, out_features), dtype=torch.float32, device=x.device)
    else:
        if (
            out.shape != (m, out_features)
            or out.dtype != torch.float32
            or out.device != x.device
            or out.stride(1) != 1
            or (m > 1 and out.stride(0) < out_features)
        ):
            raise ValueError(
                f"magi2_bf16x3_linear out must be non-overlapping FP32 "
                f"{(m, out_features)} with stride(1)==1 on {x.device}, got "
                f"({out.dtype}, {tuple(out.shape)}, {out.stride()}, {out.device})"
            )
        if m > 0 and (
            out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
            or out.untyped_storage().data_ptr() == w3.untyped_storage().data_ptr()
        ):
            raise ValueError("magi2_bf16x3_linear out must not alias x or w3 storage")
        dst = out

    if m == 0:
        return dst

    x_in = x if x.stride(1) == 1 else x.contiguous()
    w3_in = w3 if w3.is_contiguous() else w3.contiguous()

    # Tile selection: gfx950 uses 160 KiB LDS-tuned tiles; earlier HIP/CUDA
    # architectures use conservative <=48 KiB LDS tiles.
    if is_gfx950_device(x.device):
        if m <= 16384 and k % 128 == 0:
            bm, bk, num_warps, num_stages = 64, 128, 4, 2
        elif m <= 40960:
            bm, bk, num_warps, num_stages = 128, 64, 8, 2
        else:
            bm, bk, num_warps, num_stages = 256, 64, 8, 2
        extra_kwargs = {"matrix_instr_nonkdim": 16}
    elif is_hip():
        bm, bk, num_warps, num_stages = 64, 64, 4, 2
        extra_kwargs = {"matrix_instr_nonkdim": 16}
    else:
        bm = 64 if m <= 16384 else 128
        bk = 64
        num_warps = 4 if bm == 64 else 8
        num_stages = 2
        extra_kwargs = {}

    grid = (triton.cdiv(m, bm),)
    with torch.cuda.device(x.device):
        _magi2_bf16x3_linear_kernel[grid](
            x_in,
            w3_in,
            dst,
            m,
            out_features,
            k,
            x_in.stride(0),
            w3_in.stride(0),
            w3_in.stride(1),
            dst.stride(0),
            BM=bm,
            BN=n_pad,
            BK=bk,
            EVEN_N=(out_features == n_pad),
            APPLY_SIGMOID=apply_sigmoid,
            num_warps=num_warps,
            num_stages=num_stages,
            **extra_kwargs,
        )
    return dst
