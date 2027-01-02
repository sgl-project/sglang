# SPDX-License-Identifier: Apache-2.0
"""FP32-exact BF16-TC router GEMM and fused sigmoid group-limited top-k.

LingBot-Video runs its router linear in FP32 while hidden tokens arrive in BF16.
Eager ``F.linear(tokens.float(), weight.float())`` casts all tokens to FP32 and
runs SIMT FP32 SGEMM.

* When ``weight`` is stored in BF16 (default loaded checkpoint dtype), a single
  BF16 Tensor-Core GEMM with FP32 accumulation is mathematically exact for the
  FP32-promoted operands while avoiding the BF16->FP32 token copy and SIMT path.
* When ``weight`` is stored in FP32, decomposing ``weight`` into 3 exact BF16
  slices ``w0 + w1 + w2 == weight`` (Ozaki split) reconstructs all 24 IEEE FP32
  significand bits while still running on BF16 Tensor Cores with FP32
  accumulators and reading ``tokens`` once in BF16.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.ops.diffusion.common.platform import is_cuda


def split_router_weight_bf16_ozaki(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose an FP32 ``(E, H)`` router weight into 3 transposed BF16 slices."""
    w_f32 = weight.detach().float()
    w0 = w_f32.bfloat16()
    r1 = w_f32 - w0.float()
    w1 = r1.bfloat16()
    w2 = (r1 - w1.float()).bfloat16()
    return (
        w0.t().contiguous(),
        w1.t().contiguous(),
        w2.t().contiguous(),
    )


@triton.jit
def _bf16_router_gemm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, N)
    mask_m = offs_m < M

    acc = tl.zeros((BLOCK_M, N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None],
            other=0.0,
        )
        # Load transposed (BLOCK_K, N) directly from row-major (N, K) weight!
        w_tile = tl.load(
            w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk
        )
        acc = tl.dot(x_tile, w_tile, acc, out_dtype=tl.float32)

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        acc,
        mask=mask_m[:, None],
    )


@triton.jit
def _ozaki3_router_gemm_kernel(
    x_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    out_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_wk,
    stride_wn,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, N)
    mask_m = offs_m < M

    acc0 = tl.zeros((BLOCK_M, N), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, N), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None],
            other=0.0,
        )
        w0_tile = tl.load(
            w0_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        )
        acc0 = tl.dot(x_tile, w0_tile, acc0, out_dtype=tl.float32)
        w1_tile = tl.load(
            w1_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        )
        acc1 = tl.dot(x_tile, w1_tile, acc1, out_dtype=tl.float32)
        w2_tile = tl.load(
            w2_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        )
        acc2 = tl.dot(x_tile, w2_tile, acc2, out_dtype=tl.float32)

    logits = acc0 + (acc1 + acc2)
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        logits,
        mask=mask_m[:, None],
    )


@triton.jit
def _fused_sigmoid_group_topk_kernel(
    logits_ptr,
    bias_ptr,
    packed_out_ptr,
    idx_out_ptr,
    weight_out_ptr,
    M,
    route_scale,
    E: tl.constexpr,
    USE_GROUP: tl.constexpr,
    N_GROUP: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    PACK_INT32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = row < M
    offs_e = tl.arange(0, E)

    logits = tl.load(
        logits_ptr + row[:, None] * E + offs_e[None, :],
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    scores = tl.sigmoid(logits)
    bias = tl.load(bias_ptr + offs_e).to(tl.float32)
    sfc = scores + bias[None, :]

    neg_inf = float("-inf")
    if USE_GROUP:
        G_SIZE: tl.constexpr = E // N_GROUP
        sfc_g = tl.reshape(sfc, (BLOCK_M, N_GROUP, G_SIZE))
        max1 = tl.max(sfc_g, axis=2)
        idx1 = tl.argmax(sfc_g, axis=2)
        g_range = tl.arange(0, G_SIZE)[None, None, :]
        sfc_g2 = tl.where(g_range == idx1[:, :, None], neg_inf, sfc_g)
        max2 = tl.max(sfc_g2, axis=2)
        group_scores = max1 + max2

        gs_work = group_scores
        g_mask = tl.zeros((BLOCK_M, N_GROUP), dtype=tl.int1)
        g_ids = tl.arange(0, N_GROUP)[None, :]
        for _ in tl.static_range(TOPK_GROUP):
            best_g = tl.argmax(gs_work, axis=1)
            sel = g_ids == best_g[:, None]
            g_mask = g_mask | sel
            gs_work = tl.where(sel, neg_inf, gs_work)

        e_g_mask = tl.reshape(
            tl.broadcast_to(g_mask[:, :, None], (BLOCK_M, N_GROUP, G_SIZE)),
            (BLOCK_M, E),
        )
        work = tl.where(e_g_mask, sfc, neg_inf)
    else:
        work = sfc

    sel_mask = tl.zeros((BLOCK_M, E), dtype=tl.int1)
    e_ids = offs_e[None, :]
    for k_i in tl.static_range(TOP_K):
        best_e = tl.argmax(work, axis=1)
        sel = e_ids == best_e[:, None]
        sel_mask = sel_mask | sel
        work = tl.where(sel, neg_inf, work)
        if PACK_INT32:
            tl.store(
                packed_out_ptr + row * TOP_K + k_i,
                best_e.to(tl.int32),
                mask=mask_m,
            )
        else:
            tl.store(
                idx_out_ptr + row * TOP_K + k_i,
                best_e.to(tl.int64),
                mask=mask_m,
            )

    if NORM_TOPK and TOP_K > 1:
        sel_scores = tl.where(sel_mask, scores, 0.0)
        denom = tl.sum(sel_scores, axis=1) + 1e-20
        scale_row = route_scale / denom
    else:
        scale_row = tl.full((BLOCK_M,), route_scale, dtype=tl.float32)

    for k_i in tl.static_range(TOP_K):
        if PACK_INT32:
            eid = tl.load(packed_out_ptr + row * TOP_K + k_i, mask=mask_m, other=0)
        else:
            eid = tl.load(idx_out_ptr + row * TOP_K + k_i, mask=mask_m, other=0).to(
                tl.int32
            )
        sc_k = tl.sum(tl.where(e_ids == eid[:, None], scores, 0.0), axis=1)
        w_val = (sc_k * scale_row).to(tl.bfloat16)
        if PACK_INT32:
            w_u16 = w_val.to(tl.uint16, bitcast=True).to(tl.int32)
            packed = (eid << 16) | w_u16
            tl.store(packed_out_ptr + row * TOP_K + k_i, packed, mask=mask_m)
        else:
            tl.store(
                weight_out_ptr + row * TOP_K + k_i,
                w_val.to(weight_out_ptr.dtype.element_ty),
                mask=mask_m,
            )


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def can_use_lingbot_router_triton(
    tokens: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    score_func: str,
    n_group: int | None,
    topk_group: int | None,
    top_k: int,
) -> bool:
    if not (
        is_cuda()
        and tokens.is_cuda
        and weight.is_cuda
        and bias.is_cuda
        and tokens.device == weight.device == bias.device
        and tokens.ndim == 2
        and weight.ndim == 2
        and bias.ndim == 1
        and tokens.dtype == torch.bfloat16
        and weight.dtype in (torch.bfloat16, torch.float32)
        and bias.dtype in (torch.bfloat16, torch.float32)
        and tokens.is_contiguous()
        and bias.is_contiguous()
        and score_func == "sigmoid"
    ):
        return False
    m, hidden_size = tokens.shape
    num_experts, w_hidden = weight.shape
    if (
        m <= 0
        or hidden_size != w_hidden
        or bias.shape[0] != num_experts
        or hidden_size < 64
        or hidden_size % 64 != 0
        or num_experts < 16
        or num_experts > 256
        or not _is_power_of_two(num_experts)
        or top_k < 1
        or top_k > num_experts
    ):
        return False
    if n_group is not None and n_group > 1:
        if (
            topk_group is None
            or topk_group < 1
            or topk_group > n_group
            or not _is_power_of_two(n_group)
            or num_experts % n_group != 0
        ):
            return False
        g_size = num_experts // n_group
        if g_size < 2 or top_k > topk_group * g_size:
            return False
    return True


def _run_router_gemm_fp32(
    tokens: torch.Tensor,
    weight_or_splits: (torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]),
) -> torch.Tensor:
    m, hidden_size = tokens.shape
    if isinstance(weight_or_splits, tuple):
        w0_t, w1_t, w2_t = weight_or_splits
        num_experts = w0_t.shape[1]
        logits = torch.empty(
            (m, num_experts), device=tokens.device, dtype=torch.float32
        )
        block_m = 64
        block_k = 64
        _ozaki3_router_gemm_kernel[(triton.cdiv(m, block_m),)](
            tokens,
            w0_t,
            w1_t,
            w2_t,
            logits,
            m,
            K=hidden_size,
            N=num_experts,
            stride_xm=tokens.stride(0),
            stride_xk=tokens.stride(1),
            stride_wk=w0_t.stride(0),
            stride_wn=w0_t.stride(1),
            stride_om=logits.stride(0),
            stride_on=logits.stride(1),
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )
        return logits

    weight_bf16 = weight_or_splits
    num_experts = weight_bf16.shape[0]
    logits = torch.empty((m, num_experts), device=tokens.device, dtype=torch.float32)
    block_m = 64
    block_k = 64
    _bf16_router_gemm_kernel[(triton.cdiv(m, block_m),)](
        tokens,
        weight_bf16,
        logits,
        m,
        K=hidden_size,
        N=num_experts,
        stride_xm=tokens.stride(0),
        stride_xk=tokens.stride(1),
        stride_wn=weight_bf16.stride(0),
        stride_wk=weight_bf16.stride(1),
        stride_om=logits.stride(0),
        stride_on=logits.stride(1),
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return logits


def lingbot_router_ozaki_packed(
    tokens: torch.Tensor,
    weight_or_splits: (torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]),
    bias: torch.Tensor,
    *,
    n_group: int | None,
    topk_group: int | None,
    top_k: int,
    norm_topk_prob: bool,
    route_scale: float,
) -> torch.Tensor:
    """Compute packed ``(expert_id << 16 | bf16_weight_bits)`` ``int32`` routing."""
    logits = _run_router_gemm_fp32(tokens, weight_or_splits)
    m, num_experts = logits.shape
    use_group = n_group is not None and n_group > 1
    packed = torch.empty((m, top_k), device=tokens.device, dtype=torch.int32)
    block_m = 16
    _fused_sigmoid_group_topk_kernel[(triton.cdiv(m, block_m),)](
        logits,
        bias,
        packed,
        packed,  # unused when PACK_INT32=True
        tokens,  # unused when PACK_INT32=True
        m,
        float(route_scale),
        E=num_experts,
        USE_GROUP=use_group,
        N_GROUP=int(n_group) if use_group else 1,
        TOPK_GROUP=int(topk_group) if use_group else 1,
        TOP_K=int(top_k),
        NORM_TOPK=bool(norm_topk_prob),
        PACK_INT32=True,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return packed


def lingbot_router_ozaki(
    tokens: torch.Tensor,
    weight_or_splits: (torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]),
    bias: torch.Tensor,
    *,
    n_group: int | None,
    topk_group: int | None,
    top_k: int,
    norm_topk_prob: bool,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unpacked ``(top_indices, top_scores)`` using the fused TC router."""
    logits = _run_router_gemm_fp32(tokens, weight_or_splits)
    m, num_experts = logits.shape
    use_group = n_group is not None and n_group > 1
    top_indices = torch.empty((m, top_k), device=tokens.device, dtype=torch.int64)
    top_scores = torch.empty((m, top_k), device=tokens.device, dtype=tokens.dtype)
    block_m = 16
    _fused_sigmoid_group_topk_kernel[(triton.cdiv(m, block_m),)](
        logits,
        bias,
        top_indices,  # unused when PACK_INT32=False
        top_indices,
        top_scores,
        m,
        float(route_scale),
        E=num_experts,
        USE_GROUP=use_group,
        N_GROUP=int(n_group) if use_group else 1,
        TOPK_GROUP=int(topk_group) if use_group else 1,
        TOP_K=int(top_k),
        NORM_TOPK=bool(norm_topk_prob),
        PACK_INT32=False,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return top_indices, top_scores
