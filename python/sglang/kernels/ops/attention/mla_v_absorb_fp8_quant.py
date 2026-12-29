"""MLA value absorb (``attn_output @ w_vc``) with the o_proj fp8 group quant fused.

On gfx950 decode the ROCm MLA path runs ``attn_output @ w_vc`` as aiter's
``batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant`` into a
bf16 ``[M, H, V]`` buffer, then ``fused_flatten_fp8_group_quant`` turns that into the
fp8 ``[M, H * V]`` input of a block-scale o_proj plus its ``[M, H * V / 128]`` fp32
scale. This kernel does both in one launch: it is aiter's batched-GEMM body
(per-token 128-group activation quant, one 16x16x128 MFMA per K step) with
``BLOCK_SIZE_N == 128`` so that each program owns whole output quant groups, and an
epilogue that rounds the tile to bf16 (as the stored buffer) and quantizes it with
the expression of aiter's ``_fp8_quant_op``. Bit for bit the two-launch path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_GROUP = 128


@triton.jit
def absorb_bmm_tile(
    a_ptr,
    b_ptr,
    b_scale_ptr,
    batch_id,
    pid_m,
    pid_n,
    M,
    stride_am,
    stride_ab,
    stride_bb,
    stride_bk,
    stride_bn,
    K: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    DTYPE_MIN: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    """One fp32 ``[BLOCK_SIZE_M, BLOCK_SIZE_N]`` tile of head ``batch_id`` of aiter's
    ``batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant``
    (``NUM_KSPLIT == 1``, no bias, ``BLOCK_SIZE_K`` == the quant group): A [M, K] bf16
    rows at ``stride_am`` with unit-stride K, B [K, N] fp8. Same loads, masks and
    arithmetic as that kernel, so the tile is bit-identical for any BLOCK_SIZE_N."""
    EVEN_K: tl.constexpr = K % BLOCK_SIZE_K == 0
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    a_ptrs = a_ptr + (
        batch_id * stride_ab + offs_am[:, None] * stride_am + offs_k[None, :]
    )
    b_ptrs = b_ptr + (
        batch_id * stride_bb
        + offs_k[:, None] * stride_bk
        + offs_bn[None, :] * stride_bn
    )
    one_over_DTYPE_MAX = 1.0 / DTYPE_MAX
    b_scale = tl.load(b_scale_ptr)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(tl.cdiv(K, BLOCK_SIZE_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs, cache_modifier=cache_modifier)
        else:
            a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        # aiter's per-token group activation quant, as its batched GEMM
        m = tl.maximum(tl.max(tl.abs(a), axis=-1), 1e-10)[:, None]
        a_scale = m.to(tl.float32) * one_over_DTYPE_MAX
        a_scale_recip = 1.0 / a_scale
        a = tl.clamp(a * a_scale_recip, DTYPE_MIN, DTYPE_MAX).to(b_ptr.dtype.element_ty)
        accumulator += tl.dot(a, b) * a_scale
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K * stride_bk
    accumulator *= b_scale
    return accumulator


@triton.jit
def _mla_v_absorb_fp8_quant_kernel(
    a_ptr,
    b_ptr,
    b_scale_ptr,
    out_ptr,
    out_scale_ptr,
    M,
    stride_am,
    stride_ab,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_om,
    stride_sm,
    stride_sn,
    N: tl.constexpr,
    K: tl.constexpr,
    DTYPE_MAX: tl.constexpr,
    DTYPE_MIN: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    cache_modifier: tl.constexpr,
):
    batch_id = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
    pid_m = (pid // num_pid_n).to(tl.int64)
    pid_n = (pid % num_pid_n).to(tl.int64)
    accumulator = absorb_bmm_tile(
        a_ptr, b_ptr, b_scale_ptr, batch_id, pid_m, pid_n, M,
        stride_am, stride_ab, stride_bb, stride_bk, stride_bn,
        K, DTYPE_MAX, DTYPE_MIN, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
        cache_modifier,
    )  # fmt: skip
    rows = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    # the bf16 value the two-launch path stores, then aiter's _fp8_quant_op on it
    y = accumulator.to(tl.bfloat16)
    ym = tl.maximum(tl.max(tl.abs(y), axis=-1), 1e-10)
    y_scale = ym.to(tl.float32) / DTYPE_MAX
    y_recip = 1.0 / y_scale[:, None]
    yq = tl.clamp(y * y_recip, DTYPE_MIN, DTYPE_MAX)

    row_mask = rows < M
    col = batch_id * N + offs_bn
    tl.store(
        out_ptr + rows[:, None].to(tl.int64) * stride_om + col[None, :],
        yq.to(out_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )
    tl.store(
        out_scale_ptr
        + rows.to(tl.int64) * stride_sm
        + (batch_id * (N // BLOCK_SIZE_N) + pid_n) * stride_sn,
        y_scale,
        mask=row_mask,
    )


def supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    """x [M, H, K] bf16 with unit-stride K; w [H, N, K] fp8 (``w_vc.transpose(-1, -2)``)."""
    return (
        x.dim() == 3
        and w.dim() == 3
        and x.dtype == torch.bfloat16
        and w.dtype == torch.float8_e4m3fn
        and x.shape[1] == w.shape[0]
        and x.shape[2] == w.shape[2]
        and x.stride(2) == 1
        and w.shape[1] % _GROUP == 0
        and x.shape[2] % _GROUP == 0
        and 0 < x.shape[0] <= 64
    )


def mla_v_absorb_fp8_quant(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    transpose_scale: bool = False,
):
    """``(q, scale)``: the fp8 ``[M, H * N]`` and fp32 ``[M, H * N / 128]`` that
    ``fused_flatten_fp8_group_quant(bmm(x, w^T), 128, transpose_scale=...)`` returns,
    in the same layouts. x [M, H, K] bf16, w [H, N, K] fp8 e4m3, w_scale [1] fp32."""
    M, H, K = x.shape
    N = w.shape[1]
    out = torch.empty((M, H * N), dtype=torch.float8_e4m3fn, device=x.device)
    groups = H * N // _GROUP
    if transpose_scale:
        scale = torch.empty((groups, M), dtype=torch.float32, device=x.device).T
    else:
        scale = torch.empty((M, groups), dtype=torch.float32, device=x.device)
    block_m = 16 if M <= 16 else 32 if M <= 32 else 64
    finfo = torch.finfo(torch.float8_e4m3fn)
    grid = (H, triton.cdiv(M, block_m) * (N // _GROUP))
    _mla_v_absorb_fp8_quant_kernel[grid](
        x,
        w,
        w_scale,
        out,
        scale,
        M,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(2),
        w.stride(1),
        out.stride(0),
        scale.stride(0),
        scale.stride(1),
        N=N,
        K=K,
        DTYPE_MAX=finfo.max,
        DTYPE_MIN=-finfo.max,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=_GROUP,
        BLOCK_SIZE_K=_GROUP,
        cache_modifier=".cg",
        num_warps=4,
        num_stages=2,
        waves_per_eu=1,
        matrix_instr_nonkdim=16,
    )
    return out, scale
