from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_hip

_is_hip = is_hip()


@triton.jit
def fused_moe_router_cudacore_kernel(
    input_ptr,  # input (bs, hidden_dim)
    moe_router_weight_ptr,  # input (num_experts, hidden_dim)
    topk_weights_ptr,  # output (bs, topk)
    topk_ids_ptr,  # output (bs, topk)
    correction_bias_ptr,
    is_correction_bias: tl.constexpr,
    num_experts: tl.constexpr,
    BLOCK_N: tl.constexpr,
    topk: tl.constexpr,
    moe_softcapping: tl.constexpr,
    moe_renormalize: tl.constexpr,  # not supported
    hidden_dim: tl.constexpr,
    stride_am: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bias: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    # moe_router_weight is k major
    offs_n = tl.arange(0, BLOCK_N)
    expert_mask = offs_n < num_experts
    expert_offsets = offs_n.to(tl.int64)[:, None]
    if BLOCK_N == num_experts:
        router_mask = mask[None, :]
    else:
        router_mask = expert_mask[:, None] & mask[None, :]
    w_router = tl.load(
        moe_router_weight_ptr + expert_offsets * stride_bn + offsets[None, :],
        mask=router_mask,
        other=0.0,
    )

    x = tl.load(input_ptr + pid * stride_am + offsets, mask=mask, other=0.0)

    # todo: tl.dot?
    logits = tl.sum((w_router.to(tl.float32) * x[None, :].to(tl.float32)), axis=-1)

    # logit softcap
    if moe_softcapping == 0:
        logits_softcapped = logits
    else:
        # tanh is exactly 1 in fp32 beyond |x| = 20, and exp(40) cannot overflow to inf / inf
        logits_scaled = tl.minimum(tl.maximum(logits / moe_softcapping, -20.0), 20.0)
        exped = tl.exp(2 * logits_scaled)
        top = exped - 1
        bottom = exped + 1
        logits_softcapped = top / bottom * moe_softcapping

    # Add bias after softcapping
    if is_correction_bias:
        bias = tl.load(
            correction_bias_ptr + offs_n.to(tl.int64) * stride_bias,
            mask=expert_mask,
            other=0.0,
        ).to(tl.float32)
        logits_softcapped = logits_softcapped + bias

    if BLOCK_N == num_experts:
        logits_masked = logits_softcapped
    else:
        logits_masked = tl.where(expert_mask, logits_softcapped, float("-inf"))

    # topk
    out_base = pid * topk

    top1 = tl.argmax(logits_masked, axis=0)
    tl.store(topk_ids_ptr + out_base + 0, top1)

    top1_v = tl.max(logits_masked, axis=0)
    if BLOCK_N == num_experts:
        sumexp = tl.sum(tl.exp(logits_masked - top1_v), axis=0)
    else:
        sumexp = tl.sum(
            tl.where(expert_mask, tl.exp(logits_masked - top1_v), 0.0), axis=0
        )
    invsumexp = 1.0 / sumexp

    tl.store(
        topk_weights_ptr + out_base + 0,
        invsumexp,
    )

    if topk >= 2:
        top2 = tl.argmax(
            tl.where(
                expert_mask & (offs_n != top1),
                logits_masked,
                float("-inf"),
            ),
            axis=0,
        )
        tl.store(topk_ids_ptr + out_base + 1, top2)
        top2_v = tl.sum(tl.where(offs_n == top2, logits_masked, 0.0), axis=0)
        tl.store(
            topk_weights_ptr + out_base + 1,
            tl.exp(top2_v - top1_v) * invsumexp,
        )

    # probably slow
    if topk > 2:
        remaining = expert_mask & (offs_n != top1) & (offs_n != top2)
        for i in range(2, topk):
            topi = tl.argmax(
                tl.where(remaining, logits_masked, float("-inf")),
                axis=0,
            )
            remaining = remaining & (offs_n != topi)
            tl.store(topk_ids_ptr + out_base + i, topi)
            topi_v = tl.sum(tl.where(offs_n == topi, logits_masked, 0.0), axis=0)
            tl.store(
                topk_weights_ptr + out_base + i,
                tl.exp(topi_v - top1_v) * invsumexp,
            )
    # assert not moe_renormalize, "moe weight renormalization not implemented"


def fused_moe_router_cudacore(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    topk: int,
    moe_softcapping: float,
    correction_bias: Optional[torch.Tensor] = None,
):
    assert len(x.shape) == 2 and x.shape[1] == router_weight.shape[1]
    bs, hidden_dim = x.shape
    num_experts = router_weight.shape[0]
    assert 1 <= topk <= num_experts, (
        f"topk ({topk}) must satisfy 1 <= topk <= num_experts ({num_experts})"
    )
    if correction_bias is not None:
        assert correction_bias.ndim == 1 and correction_bias.shape[0] == num_experts

    topk_weights = torch.empty((bs, topk), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((bs, topk), dtype=torch.int32, device=x.device)
    if bs == 0:
        return topk_weights, topk_ids

    if x.stride(1) != 1:
        x = x.contiguous()
    if router_weight.stride(1) != 1:
        router_weight = router_weight.contiguous()

    is_correction_bias = correction_bias is not None
    stride_bias = correction_bias.stride(0) if is_correction_bias else 1
    block_n = 1 << (num_experts - 1).bit_length()

    max_warps = 16 if _is_hip else 32
    block_size = 1 << (hidden_dim - 1).bit_length()
    cdiv_h = (hidden_dim + 255) // 256
    num_warps = max(min(1 << (cdiv_h - 1).bit_length(), max_warps), 4)

    fused_moe_router_cudacore_kernel[(bs,)](
        x,
        router_weight,
        topk_weights,
        topk_ids,
        correction_bias,
        is_correction_bias,
        num_experts,
        block_n,
        topk,
        moe_softcapping,
        False,
        hidden_dim,
        x.stride(0),
        router_weight.stride(0),
        stride_bias,
        block_size,
        num_warps=num_warps,
    )

    return topk_weights, topk_ids


@triton.jit
def fused_moe_router_tensorcore_kernel(
    a_ptr,  # input (bs, hidden_dim)
    b_ptr,  # input (num_experts, hidden_dim)
    topk_weights_ptr,  # output (bs, topk)
    topk_ids_ptr,  # output (bs, topk)
    bs,
    num_experts: tl.constexpr,
    topk: tl.constexpr,  # only support topk <= 2
    moe_softcapping: tl.constexpr,
    moe_renormalize: tl.constexpr,  # not supported
    correction_bias_ptr,
    is_correction_bias: tl.constexpr,
    K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bias: tl.constexpr,
    dp_attn_workaround_flag: tl.constexpr,
):
    # 1. get block id
    pid = tl.program_id(axis=0).to(tl.int64)
    bs_i64 = tl.cast(bs, tl.int64)

    # 2. create pointers for the first block of A and B
    # 2.1. setup a_ptrs with offsets in m and k
    offs_m = pid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)[:, None].to(tl.int64)
    bs_mask = offs_m < bs_i64
    offs_k = tl.arange(0, BLOCK_SIZE_K)[None, :]
    a_ptrs = a_ptr + (offs_m * stride_am + offs_k)

    # 2.2. setup b_ptrs with offsets in k and n.
    #      Note: b matrix is k-major.
    offs_n = tl.arange(0, BLOCK_SIZE_N)[:, None]
    expert_mask = offs_n < num_experts
    b_ptrs = b_ptr + (offs_n.to(tl.int64) * stride_bn + offs_k)

    # 3. Create an accumulator of float32 of size [BLOCK_SIZE_M, BLOCK_SIZE_N]
    #    3.1. iterate in K dimension
    #    3.2. transpose tile B
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, K // BLOCK_SIZE_K):  # hidden_dim % BLOCK_SIZE_K == 0
        a = tl.load(
            a_ptrs,
            mask=bs_mask,
            other=0.0,
        ).to(tl.float32)
        b = tl.load(b_ptrs, mask=expert_mask, other=0.0).to(tl.float32).T
        acc += tl.dot(a, b)

        # Advance the ptrs to the next K block.
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K

    # 4. logit softcap
    if moe_softcapping == 0:
        logits_softcapped = acc
    else:
        # tanh is exactly 1 in fp32 beyond |x| = 20, and exp(40) cannot overflow to inf / inf
        logits_scaled = tl.minimum(tl.maximum(acc / moe_softcapping, -20.0), 20.0)
        exped = tl.exp(2 * logits_scaled)
        logits_softcapped = (exped - 1) / (exped + 1) * moe_softcapping

    # Add bias after softcapping
    if is_correction_bias:
        bias = tl.load(
            correction_bias_ptr
            + tl.arange(0, BLOCK_SIZE_N)[None, :].to(tl.int64) * stride_bias,
            mask=expert_mask.T,
            other=0.0,
        ).to(tl.float32)
        logits_softcapped = logits_softcapped + bias

    if dp_attn_workaround_flag:
        logits_softcapped = tl.where(
            logits_softcapped != logits_softcapped, -1e9, logits_softcapped
        )

    # 5. top1
    arange_block_size_n = tl.arange(0, BLOCK_SIZE_N)[None, :]
    cond_top1 = arange_block_size_n < num_experts
    top1 = tl.argmax(tl.where(cond_top1, logits_softcapped, float("-inf")), axis=1)
    top1_v = tl.max(
        tl.where(cond_top1, logits_softcapped, float("-inf")), axis=1, keep_dims=True
    )
    top1_invsumexp = 1.0 / tl.sum(
        tl.where(cond_top1, tl.exp(logits_softcapped - top1_v), 0.0), axis=1
    )

    # 6. store top1 to output
    bs_topk = bs_i64 * topk
    offs_top1 = pid * topk * BLOCK_SIZE_M + topk * tl.arange(0, BLOCK_SIZE_M).to(
        tl.int64
    )
    top1_mask = offs_top1 < bs_topk
    tl.store(topk_ids_ptr + offs_top1, top1, mask=top1_mask)
    tl.store(
        topk_weights_ptr + offs_top1,
        top1_invsumexp,
        mask=top1_mask,
    )

    # 7. handle topk == 2
    if topk == 2:
        cond_top2 = (arange_block_size_n < num_experts) & (
            arange_block_size_n != top1[:, None]
        )
        top2 = tl.argmax(
            tl.where(cond_top2, logits_softcapped, float("-inf")),
            axis=1,
            keep_dims=True,
        )
        top2_v = tl.sum(
            tl.where(arange_block_size_n == top2, logits_softcapped, 0.0),
            axis=1,
            keep_dims=True,
        )
        top2_invsumexp = tl.exp(top2_v - top1_v) * top1_invsumexp[:, None]

        # store top2
        offs_top2 = (
            pid * topk * BLOCK_SIZE_M
            + topk * tl.arange(0, BLOCK_SIZE_M)[:, None].to(tl.int64)
            + 1
        )
        top2_mask = offs_top2 < bs_topk
        tl.store(topk_ids_ptr + offs_top2, top2, mask=top2_mask)
        tl.store(
            topk_weights_ptr + offs_top2,
            top2_invsumexp,
            mask=top2_mask,
        )


def fused_moe_router_tensorcore(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    topk: int,
    moe_softcapping: float,
    BLOCK_SIZE_M: int,
    BLOCK_SIZE_N: int,
    BLOCK_SIZE_K: int,
    correction_bias: Optional[torch.Tensor] = None,
):
    assert len(x.shape) == 2 and x.shape[1] == router_weight.shape[1]
    bs, hidden_dim = x.shape
    num_experts = router_weight.shape[0]

    assert 1 <= topk <= num_experts, (
        f"topk ({topk}) must satisfy 1 <= topk <= num_experts ({num_experts})"
    )
    assert num_experts <= BLOCK_SIZE_N
    assert BLOCK_SIZE_N >= 16 and (BLOCK_SIZE_N & (BLOCK_SIZE_N - 1)) == 0, (
        f"BLOCK_SIZE_N ({BLOCK_SIZE_N}) must be a power of 2 >= 16"
    )
    assert hidden_dim % BLOCK_SIZE_K == 0
    assert topk <= 2
    if correction_bias is not None:
        assert correction_bias.ndim == 1 and correction_bias.shape[0] == num_experts

    topk_weights = torch.empty((bs, topk), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((bs, topk), dtype=torch.int32, device=x.device)
    if bs == 0:
        return topk_weights, topk_ids

    if x.stride(1) != 1:
        x = x.contiguous()
    if router_weight.stride(1) != 1:
        router_weight = router_weight.contiguous()

    is_correction_bias = correction_bias is not None
    stride_bias = correction_bias.stride(0) if is_correction_bias else 1

    grid = (triton.cdiv(bs, BLOCK_SIZE_M) * triton.cdiv(num_experts, BLOCK_SIZE_N),)

    # TODO(ch-wan): temporary workaround for dp attention. We should support masked
    # router to skip padded tokens.
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    dp_attn_workaround_flag = is_dp_attention_enabled()

    fused_moe_router_tensorcore_kernel[grid](
        x,
        router_weight,
        topk_weights,
        topk_ids,
        bs,
        num_experts,
        topk,
        moe_softcapping,
        False,
        correction_bias,
        is_correction_bias,
        hidden_dim,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        x.stride(0),
        router_weight.stride(0),
        stride_bias,
        dp_attn_workaround_flag,
    )

    return topk_weights, topk_ids


def fused_moe_router_shim(
    moe_softcapping,
    hidden_states,
    gating_output,
    topk,
    renormalize,
    correction_bias: Optional[torch.Tensor] = None,
    enable_deterministic_inference: bool = False,
):
    assert not renormalize
    assert (
        len(hidden_states.shape) == 2
        and hidden_states.shape[1] == gating_output.shape[1]
    )
    bs, hidden_dim = hidden_states.shape
    num_experts = gating_output.shape[0]
    assert 1 <= topk <= num_experts, (
        f"topk ({topk}) must satisfy 1 <= topk <= num_experts ({num_experts})"
    )

    BLOCK_SIZE_M = 32

    BLOCK_SIZE_N = 1 << (max(num_experts, 16) - 1).bit_length()
    BLOCK_SIZE_K = (
        256 if num_experts < 256 else 64
    )  # if experts are large, need to use smaller k block or shared memory OOM

    if (
        (bs >= 512 or num_experts > 8)
        and topk <= 2
        and hidden_dim % BLOCK_SIZE_K == 0
        # we keep using single kernel to avoid non-deterministic behavior
        and not enable_deterministic_inference
    ):
        # if large batch size or large expert, use kernel that uses tensorcore in matmul
        return fused_moe_router_tensorcore(
            x=hidden_states,
            router_weight=gating_output,
            topk=topk,
            moe_softcapping=moe_softcapping,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
            correction_bias=correction_bias,
        )
    else:
        # if smaller, use kernel that does not use tensorcore in matmul
        return fused_moe_router_cudacore(
            x=hidden_states,
            router_weight=gating_output,
            topk=topk,
            moe_softcapping=moe_softcapping,
            correction_bias=correction_bias,
        )
