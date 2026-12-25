# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Fused on-the-fly MXFP4 (W4A16) Triton MoE GEMV and GEMM kernels for RDNA4.

Unpacks OCP MXFP4 E2M1 nibbles and E8M0 block scales (block size 32) directly
in registers inside the MoE GEMV/GEMM kernels, avoiding materializing BF16
expert weights in HBM and requiring zero load-time weight repacking.

Works on AMD RDNA4 (gfx1200/gfx1201, Wave32, 64 KiB LDS) as well as any other
Triton-supported GPU, and is HIP/CUDA-graph safe (no host synchronization).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)


@triton.jit
def _e2m1_to_f32(code):
    exp = (code >> 1) & 0x3
    mantissa = code & 0x1
    nonzero = (exp > 0) | (mantissa > 0)
    f32_exp = tl.where(nonzero, exp + 126, 0)
    f32_mantissa = tl.where(exp > 0, mantissa, 0)
    bits = ((code >> 3) << 31) | (f32_exp << 23) | (f32_mantissa << 22)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e8m0_to_f32(scale_u8):
    s = scale_u8.to(tl.int32)
    # Per OCP MX v1.0 / torch.float8_e8m0fnu: 0x00 -> 2^-127, 0xFF -> quiet NaN.
    bits = tl.where(s == 255, 0x7FC00000, tl.where(s == 0, 0x00400000, s << 23))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _fused_mxfp4_moe_gemv_kernel(
    a_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    expert_map_ptr,
    N,
    K,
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
    top_k: tl.constexpr,
    A_IS_EXPANDED: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    slot = tl.program_id(0)
    pid_n = tl.program_id(1)

    expert_id = tl.load(topk_ids_ptr + slot).to(tl.int64)
    if HAS_EXPERT_MAP and expert_id >= 0:
        expert_id = tl.load(expert_map_ptr + expert_id).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    if expert_id < 0:
        tl.store(
            c_ptr + slot.to(tl.int64) * stride_cm + offs_n * stride_cn,
            tl.zeros((BLOCK_N,), dtype=c_ptr.dtype.element_ty),
            mask=mask_n,
        )
        return

    a_row = slot if A_IS_EXPANDED else (slot // top_k)
    a_base = a_ptr + a_row.to(tl.int64) * stride_am
    b_base = b_ptr + expert_id * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
    bs_base = (
        bs_ptr + expert_id * stride_bse + offs_n[:, None].to(tl.int64) * stride_bsn
    )

    HALF_K: tl.constexpr = BLOCK_K // 2
    NUM_SCALES: tl.constexpr = BLOCK_K // 32
    offs_k_full = tl.arange(0, BLOCK_K)
    offs_k_half = tl.arange(0, HALF_K)
    offs_k_scale = tl.arange(0, NUM_SCALES)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        k_full = k + offs_k_full
        a_vec = tl.load(a_base + k_full * stride_ak, mask=k_full < K, other=0.0).to(
            tl.float32
        )
        a_lo, a_hi = tl.split(tl.reshape(a_vec, (HALF_K, 2)))

        k_half = (k // 2) + offs_k_half
        packed = tl.load(
            b_base + k_half[None, :] * stride_bk,
            mask=mask_n[:, None] & (k_half[None, :] < (K // 2)),
            other=0,
        ).to(tl.int32)

        k_sc = (k // 32) + offs_k_scale
        sc = _e8m0_to_f32(
            tl.load(
                bs_base + k_sc[None, :] * stride_bsk,
                mask=mask_n[:, None] & (k_sc[None, :] < (K // 32)),
                other=127,
            )
        )
        sc_rep = tl.reshape(
            tl.broadcast_to(sc[:, :, None], (BLOCK_N, NUM_SCALES, 16)),
            (BLOCK_N, HALF_K),
        )

        w_lo = _e2m1_to_f32(packed & 0xF) * sc_rep
        w_hi = _e2m1_to_f32(packed >> 4) * sc_rep

        acc += tl.sum(w_lo * a_lo[None, :] + w_hi * a_hi[None, :], axis=1)

    if MUL_ROUTED_WEIGHT:
        rw = tl.load(topk_w_ptr + slot).to(tl.float32)
        acc = acc * rw

    tl.store(
        c_ptr + slot.to(tl.int64) * stride_cm + offs_n * stride_cn,
        acc.to(c_ptr.dtype.element_ty),
        mask=mask_n,
    )


@triton.jit
def _fused_mxfp4_moe_gemm_kernel(
    a_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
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
    top_k_div: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    if off_experts == -1:
        c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        tl.store(
            c_ptrs,
            tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=c_ptr.dtype.element_ty),
            mask=token_mask[:, None] & (offs_cn[None, :] < N),
        )
        return

    HALF_K: tl.constexpr = BLOCK_SIZE_K // 2
    NUM_SCALES: tl.constexpr = BLOCK_SIZE_K // 32
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_kh = tl.arange(0, HALF_K)
    offs_ks = tl.arange(0, NUM_SCALES)

    a_ptrs = (
        a_ptr
        + (offs_token[:, None] // top_k_div) * stride_am
        + offs_k[None, :] * stride_ak
    )
    b_base = b_ptr + off_experts * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
    bs_base = (
        bs_ptr + off_experts * stride_bse + offs_n[:, None].to(tl.int64) * stride_bsn
    )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_off = k * BLOCK_SIZE_K
        a = tl.load(
            a_ptrs + k_off * stride_ak,
            mask=token_mask[:, None] & ((k_off + offs_k[None, :]) < K),
            other=0.0,
        )
        kh = (k_off // 2) + offs_kh
        packed = tl.load(
            b_base + kh[None, :] * stride_bk,
            mask=kh[None, :] < (K // 2),
            other=0,
        ).to(tl.int32)
        ks = (k_off // 32) + offs_ks
        sc = _e8m0_to_f32(
            tl.load(
                bs_base + ks[None, :] * stride_bsk,
                mask=ks[None, :] < (K // 32),
                other=127,
            )
        )
        sc_rep = tl.reshape(
            tl.broadcast_to(sc[:, :, None], (BLOCK_SIZE_N, NUM_SCALES, 16)),
            (BLOCK_SIZE_N, HALF_K),
        )
        w_lo = (_e2m1_to_f32(packed & 0xF) * sc_rep).to(a.dtype)
        w_hi = (_e2m1_to_f32(packed >> 4) * sc_rep).to(a.dtype)
        b_nk = tl.reshape(tl.join(w_lo, w_hi), (BLOCK_SIZE_N, BLOCK_SIZE_K))
        b_kn = tl.trans(b_nk)
        accumulator = tl.dot(a, b_kn, accumulator)

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator = accumulator * moe_weight[:, None]

    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(
        c_ptrs,
        accumulator.to(c_ptr.dtype.element_ty),
        mask=token_mask[:, None] & (offs_cn[None, :] < N),
    )


def invoke_fused_mxfp4_moe_gemv(
    a: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    c: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    a_is_expanded: bool,
    mul_routed_weight: bool,
    expert_map: torch.Tensor | None = None,
) -> None:
    num_tokens, top_k = topk_ids.shape
    num_slots = num_tokens * top_k
    if num_slots == 0:
        return
    N = b.shape[1]
    K = b.shape[2] * 2
    if b_scale.ndim == 2:
        b_scale = b_scale.view(b.shape[0], N, K // 32)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    c_2d = c.view(num_slots, N)
    a_2d = a.view(-1, K)

    if a_is_expanded and num_tokens == 1 and K >= 1024 and N <= 1024:
        block_n, block_k = 16, 256
    else:
        block_n, block_k = 32, 128

    grid = (num_slots, triton.cdiv(N, block_n))
    _fused_mxfp4_moe_gemv_kernel[grid](
        a_2d,
        b,
        b_scale,
        c_2d,
        flat_ids,
        flat_w,
        expert_map if expert_map is not None else flat_ids,
        N,
        K,
        a_2d.stride(0),
        a_2d.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b_scale.stride(0),
        b_scale.stride(1),
        b_scale.stride(2),
        c_2d.stride(0),
        c_2d.stride(1),
        top_k=top_k,
        A_IS_EXPANDED=a_is_expanded,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        HAS_EXPERT_MAP=expert_map is not None,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )


def invoke_fused_mxfp4_moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    top_k_div: int,
    num_valid_tokens: int,
    mul_routed_weight: bool,
    block_size_m: int = 16,
    block_size_n: int = 64,
    block_size_k: int = 64,
) -> None:
    N = b.shape[1]
    K = b.shape[2] * 2
    if b_scale.ndim == 2:
        b_scale = b_scale.view(b.shape[0], N, K // 32)
    em = sorted_token_ids.shape[0]
    c_2d = c.view(-1, N)
    a_2d = a.view(-1, K)
    flat_w = topk_weights.reshape(-1)
    grid = (triton.cdiv(em, block_size_m) * triton.cdiv(N, block_size_n),)
    _fused_mxfp4_moe_gemm_kernel[grid](
        a_2d,
        b,
        b_scale,
        c_2d,
        flat_w,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        em,
        num_valid_tokens,
        a_2d.stride(0),
        a_2d.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b_scale.stride(0),
        b_scale.stride(1),
        b_scale.stride(2),
        c_2d.stride(0),
        c_2d.stride(1),
        top_k_div=top_k_div,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        BLOCK_SIZE_M=block_size_m,
        BLOCK_SIZE_N=block_size_n,
        BLOCK_SIZE_K=block_size_k,
        GROUP_SIZE_M=8,
        num_warps=4,
        num_stages=1,
    )


def _apply_moe_activation(
    gate_up: torch.Tensor,
    *,
    activation: str = "silu",
    gemm1_alpha: float | None = None,
    gemm1_clamp_limit: float | None = None,
    swiglu_limit: float | None = None,
    gate_up_interleaved: bool = False,
) -> torch.Tensor:
    """Apply MoE gate/up activation to `[num_slots, N13]`."""
    if activation == "relu2_no_mul":
        return F.relu(gate_up).square()

    if gate_up_interleaved or gemm1_alpha is not None:
        gate = gate_up[..., 0::2]
        up = gate_up[..., 1::2]
    else:
        gate, up = gate_up.chunk(2, dim=-1)

    if gemm1_alpha is not None:
        limit = gemm1_clamp_limit if gemm1_clamp_limit is not None else swiglu_limit
        gate_f = gate.float()
        up_f = up.float()
        if limit is not None:
            gate_f = gate_f.clamp(max=limit)
            up_f = up_f.clamp(min=-limit, max=limit)
        return (gate_f * torch.sigmoid(gate_f * gemm1_alpha) * (up_f + 1.0)).to(
            gate_up.dtype
        )

    if activation == "gelu":
        return F.gelu(gate) * up

    if swiglu_limit is not None:
        gate_f = gate.float().clamp(max=swiglu_limit)
        up_f = up.float().clamp(min=-swiglu_limit, max=swiglu_limit)
        return (F.silu(gate_f) * up_f).to(gate_up.dtype)

    return F.silu(gate) * up


def _add_expert_bias(
    out: torch.Tensor,
    bias: torch.Tensor | None,
    topk_ids: torch.Tensor,
    *,
    topk_weights: torch.Tensor | None = None,
) -> None:
    if bias is None:
        return
    flat_ids = topk_ids.reshape(-1)
    valid = flat_ids >= 0
    safe_ids = flat_ids.clamp(min=0).long()
    b = bias[safe_ids].to(out.dtype)
    if topk_weights is not None:
        b = b * topk_weights.reshape(-1, 1).to(out.dtype)
    b = torch.where(valid.unsqueeze(-1), b, torch.zeros_like(b))
    out.add_(b)


def fused_mxfp4_w4a16_moe(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    routed_scaling_factor: float | None = None,
    gemm1_alpha: float | None = None,
    gemm1_clamp_limit: float | None = None,
    swiglu_limit: float | None = None,
    gate_up_interleaved: bool = False,
    gemv_max_tokens: int = 4,
    block_size_m: int = 16,
) -> torch.Tensor:
    """Run 2-stage W4A16 MXFP4 MoE directly on packed uint8 weights + E8M0 scales."""
    num_tokens, hidden_size = hidden_states.shape
    if num_tokens == 0:
        return hidden_states.new_empty((0, hidden_size))

    top_k = topk_ids.shape[1]
    num_slots = num_tokens * top_k
    num_local_experts = w13_weight.shape[0]
    n13 = w13_weight.shape[1]
    n2 = w2_weight.shape[1]

    topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
    topk_weights_f32 = topk_weights.to(torch.float32).contiguous()
    if routed_scaling_factor is not None and routed_scaling_factor != 1.0:
        topk_weights_f32 = topk_weights_f32 * routed_scaling_factor

    x = hidden_states
    if apply_router_weight_on_input:
        x = (x.unsqueeze(1) * topk_weights_f32.unsqueeze(-1).to(x.dtype)).reshape(
            num_slots, hidden_size
        )

    intermediate_1 = hidden_states.new_empty((num_slots, n13))
    out_slots = hidden_states.new_empty((num_slots, n2))

    use_gemv = num_tokens <= gemv_max_tokens
    if use_gemv:
        invoke_fused_mxfp4_moe_gemv(
            x,
            w13_weight,
            w13_weight_scale,
            intermediate_1,
            topk_ids_i32,
            topk_weights_f32,
            a_is_expanded=apply_router_weight_on_input,
            mul_routed_weight=False,
        )
    else:
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids_i32, block_size_m, num_local_experts
        )
        invoke_fused_mxfp4_moe_gemm(
            x,
            w13_weight,
            w13_weight_scale,
            intermediate_1,
            topk_weights_f32,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            top_k_div=1 if apply_router_weight_on_input else top_k,
            num_valid_tokens=num_slots,
            mul_routed_weight=False,
            block_size_m=block_size_m,
        )

    _add_expert_bias(intermediate_1, w13_bias, topk_ids_i32)

    act_out = _apply_moe_activation(
        intermediate_1,
        activation=activation,
        gemm1_alpha=gemm1_alpha,
        gemm1_clamp_limit=gemm1_clamp_limit,
        swiglu_limit=swiglu_limit,
        gate_up_interleaved=gate_up_interleaved,
    )

    mul_w2 = not apply_router_weight_on_input
    if use_gemv:
        invoke_fused_mxfp4_moe_gemv(
            act_out,
            w2_weight,
            w2_weight_scale,
            out_slots,
            topk_ids_i32,
            topk_weights_f32,
            a_is_expanded=True,
            mul_routed_weight=mul_w2,
        )
    else:
        invoke_fused_mxfp4_moe_gemm(
            act_out,
            w2_weight,
            w2_weight_scale,
            out_slots,
            topk_weights_f32,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            top_k_div=1,
            num_valid_tokens=num_slots,
            mul_routed_weight=mul_w2,
            block_size_m=block_size_m,
        )

    _add_expert_bias(
        out_slots,
        w2_bias,
        topk_ids_i32,
        topk_weights=topk_weights_f32 if mul_w2 else None,
    )

    output = out_slots.view(num_tokens, top_k, n2).sum(dim=1)
    if n2 > hidden_size:
        output = output[:, :hidden_size]
    return output
