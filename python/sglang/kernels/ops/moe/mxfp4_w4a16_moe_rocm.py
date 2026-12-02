"""MXFP4-weight x BF16-activation MoE for non-gated experts on ROCm (gfx950).

The experts keep the checkpoint's MXFP4 layout: packed E2M1 ``[E, N, K / 2]`` uint8
(element 2j in the low nibble of byte j) and UE8M0 scales ``[E, N, K / 32]`` uint8.
Each projection is one grouped ``tl.dot_scaled`` kernel over the routes sorted by
expert (``moe_align_block_size``). Activations stay BF16, so a projection equals the
BF16 GEMM of the dequantized weights up to accumulation order.

  * up: reads each route's token row (``route // top_k``) and applies the activation
    to the BF16-rounded product in fp32, one BF16 row per route;
  * down: one unweighted BF16 row per route, ``[T, top_k, H]``.

Routes to experts this rank does not hold (id -1) get zero rows. Without
``no_combine`` the routes are weighted and summed in fp32.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)

_ACTIVATIONS = {None: 0, "relu2": 1}
_BLOCK_N = 128
_BLOCK_K = 128


@triton.jit
def _mxfp4_w4a16_grouped_gemm_kernel(
    a_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    num_experts,
    N,
    K,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bse,
    stride_bsn,
    stride_bsk,
    stride_cm,
    stride_cn,
    A_DIV: tl.constexpr,
    ACTIVATION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(num_tokens_post_padded_ptr):
        return

    offs_tid = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_token = tl.load(sorted_token_ids_ptr + offs_tid).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = token_mask[:, None] & n_mask[None, :]

    if (off_e < 0) | (off_e >= num_experts):
        # Another rank's expert: its routes read as zero rows.
        zeros = tl.zeros((BLOCK_M, BLOCK_N), dtype=c_ptr.dtype.element_ty)
        tl.store(c_ptrs, zeros, mask=c_mask)
        return

    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, BLOCK_K // 2)
    offs_ks = tl.arange(0, BLOCK_K // 32)
    a_row = offs_token // A_DIV
    a_ptrs = a_ptr + a_row[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = (
        b_ptr
        + off_e * stride_be
        + offs_n[:, None] * stride_bn
        + offs_kb[None, :] * stride_bk
    )
    bs_ptrs = (
        b_scale_ptr
        + off_e * stride_bse
        + offs_n[:, None] * stride_bsn
        + offs_ks[None, :] * stride_bsk
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[:, None], other=0)
        bs = tl.load(bs_ptrs, mask=n_mask[:, None], other=0)
        # rhs: [BLOCK_K / 2, BLOCK_N] E2M1 packed along K, scales [BLOCK_N, BLOCK_K / 32].
        acc = tl.dot_scaled(a, None, "bf16", b.T, bs, "e2m1", acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += (BLOCK_K // 2) * stride_bk
        bs_ptrs += (BLOCK_K // 32) * stride_bsk

    out = acc.to(c_ptr.dtype.element_ty)
    if ACTIVATION == 1:
        # ReLU² of the rounded product, computed in fp32.
        x = tl.maximum(out.to(tl.float32), 0.0)
        out = (x * x).to(c_ptr.dtype.element_ty)
    tl.store(c_ptrs, out, mask=c_mask)


def _grouped_gemm(
    a: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    num_routes: int,
    a_div: int,
    activation: Optional[str],
    block_m: int,
) -> torch.Tensor:
    """``[num_routes, N]`` rows: route r times its expert's ``w`` (``[E, N, K / 2]``)."""
    num_experts, n, k_packed = w.shape
    k = 2 * k_packed
    if a.shape[-1] != k or k % _BLOCK_K != 0:
        raise ValueError(
            f"MXFP4 MoE needs K = 2 * packed K, a multiple of {_BLOCK_K}; got "
            f"activation width {a.shape[-1]} and weights {tuple(w.shape)}"
        )
    if w_scale.shape != (num_experts, n, k // 32):
        raise ValueError(
            f"MXFP4 scales {tuple(w_scale.shape)} do not match weights {tuple(w.shape)}"
        )
    out = torch.empty((num_routes, n), dtype=a.dtype, device=a.device)
    grid = (
        triton.cdiv(sorted_token_ids.shape[0], block_m),
        triton.cdiv(n, _BLOCK_N),
    )
    _mxfp4_w4a16_grouped_gemm_kernel[grid](
        a,
        w,
        w_scale,
        out,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_experts,
        n,
        k,
        num_routes,
        a.stride(0),
        a.stride(1),
        w.stride(0),
        w.stride(1),
        w.stride(2),
        w_scale.stride(0),
        w_scale.stride(1),
        w_scale.stride(2),
        out.stride(0),
        out.stride(1),
        A_DIV=a_div,
        ACTIVATION=_ACTIVATIONS[activation],
        BLOCK_M=block_m,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        num_warps=4 if block_m <= 16 else 8,
    )
    return out


def fused_experts_mxfp4_w4a16(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str,
    is_gated: bool,
    no_combine: bool,
) -> torch.Tensor:
    """Non-gated MXFP4 experts on ``hidden_states`` ``[T, K]`` (BF16).

    ``w1`` ``[E, I, K / 2]``, ``w2`` ``[E, H, I / 2]`` with their UE8M0 scales;
    ``topk_ids`` are this rank's local expert ids, anything outside ``[0, E)``
    belongs to another rank. Returns the unweighted ``[T, top_k, H]`` route rows
    with ``no_combine``, else their ``topk_weights``-weighted sum ``[T, H]``.
    """
    if is_gated or activation not in _ACTIVATIONS or activation is None:
        raise NotImplementedError(
            f"MXFP4 w4a16 MoE supports non-gated relu2 experts; got {activation=} "
            f"{is_gated=}"
        )
    num_tokens, top_k = topk_ids.shape
    num_routes = num_tokens * top_k
    num_local_experts = w1.shape[0]
    topk_ids = topk_ids.to(torch.int32, copy=True)
    topk_ids.masked_fill_((topk_ids < 0) | (topk_ids >= num_local_experts), -1)
    block_m = 16 if num_routes <= 1024 else 64
    sorted_ids, expert_ids, num_post = moe_align_block_size(
        topk_ids, block_m, num_local_experts
    )
    hidden_states = hidden_states.contiguous()
    up = _grouped_gemm(
        hidden_states,
        w1,
        w1_scale,
        sorted_ids,
        expert_ids,
        num_post,
        num_routes=num_routes,
        a_div=top_k,
        activation=activation,
        block_m=block_m,
    )
    down = _grouped_gemm(
        up,
        w2,
        w2_scale,
        sorted_ids,
        expert_ids,
        num_post,
        num_routes=num_routes,
        a_div=1,
        activation=None,
        block_m=block_m,
    ).view(num_tokens, top_k, -1)
    if no_combine:
        return down
    weighted = down.float() * topk_weights.float().unsqueeze(-1)
    return weighted.sum(dim=1).to(hidden_states.dtype)
