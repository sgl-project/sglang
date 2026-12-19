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
    stride_xm: tl.int64,
    stride_xk: tl.int64,
    stride_wn: tl.int64,
    stride_wk: tl.int64,
    stride_cb: tl.int64,
    is_correction_bias: tl.constexpr,
    num_experts: tl.constexpr,
    topk: tl.constexpr,
    moe_softcapping: tl.constexpr,
    moe_renormalize: tl.constexpr,  # not supported
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE_E: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim
    offsets_i64 = offsets.to(tl.int64)

    # moe_router_weight is (num_experts, hidden_dim)
    expert_ids = tl.arange(0, BLOCK_SIZE_E)
    expert_mask = expert_ids < num_experts
    expert_offsets = expert_ids[:, None].to(tl.int64)
    router_mask = expert_mask[:, None] & mask[None, :]
    w_router = tl.load(
        moe_router_weight_ptr
        + expert_offsets * stride_wn
        + offsets_i64[None, :] * stride_wk,
        mask=router_mask,
        other=0.0,
    )

    x = tl.load(
        input_ptr + pid * stride_xm + offsets_i64 * stride_xk,
        mask=mask,
        other=0.0,
    )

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
            correction_bias_ptr + expert_ids.to(tl.int64) * stride_cb,
            mask=expert_mask,
            other=0.0,
        ).to(tl.float32)
        logits_softcapped = logits_softcapped + bias

    logits_softcapped = tl.where(expert_mask, logits_softcapped, float("-inf"))

    # topk
    # assert 1 <= topk <= num_experts
    out_base = pid * topk

    # 5.38 us

    top1 = tl.argmax(logits_softcapped, axis=0)
    tl.store(topk_ids_ptr + out_base + 0, top1)  # 5.63 us

    top1_v = tl.max(logits_softcapped, axis=0)
    invsumexp = 1.0 / tl.sum(
        tl.where(expert_mask, tl.exp(logits_softcapped - top1_v), 0.0), axis=0
    )

    tl.store(
        topk_weights_ptr + out_base + 0,
        invsumexp,
    )  # 5.73 us

    if topk >= 2:
        top2 = tl.argmax(
            tl.where(
                expert_mask & (expert_ids != top1), logits_softcapped, float("-inf")
            ),
            axis=0,
        )
        tl.store(topk_ids_ptr + out_base + 1, top2)
        top2_v = tl.sum(tl.where(expert_ids == top2, logits_softcapped, 0.0), axis=0)
        tl.store(
            topk_weights_ptr + out_base + 1,
            tl.exp(top2_v - top1_v) * invsumexp,
        )  # 5.95us

    # probably slow
    if topk > 2:
        remaining_mask = expert_mask & (expert_ids != top1) & (expert_ids != top2)
        for i in range(2, topk):
            topi = tl.argmax(
                tl.where(remaining_mask, logits_softcapped, float("-inf")), axis=0
            )
            remaining_mask = remaining_mask & (expert_ids != topi)
            tl.store(topk_ids_ptr + out_base + i, topi)
            topi_v = tl.sum(
                tl.where(expert_ids == topi, logits_softcapped, 0.0), axis=0
            )
            tl.store(
                topk_weights_ptr + out_base + i,
                tl.exp(topi_v - top1_v) * invsumexp,
            )
    # assert not moe_renormalize, "moe weight renormalization not implemented"


def _validate_router_inputs(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    topk: int,
    correction_bias: Optional[torch.Tensor],
):
    assert (
        x.ndim == 2 and router_weight.ndim == 2 and x.shape[1] == router_weight.shape[1]
    )
    bs, hidden_dim = x.shape
    num_experts = router_weight.shape[0]
    assert num_experts > 0
    assert 1 <= topk <= num_experts
    if correction_bias is not None:
        assert correction_bias.ndim == 1 and correction_bias.shape[0] == num_experts
    return bs, hidden_dim, num_experts


def fused_moe_router_cudacore(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    topk: int,
    moe_softcapping: float,
    correction_bias: Optional[torch.Tensor] = None,
):
    bs, hidden_dim, num_experts = _validate_router_inputs(
        x, router_weight, topk, correction_bias
    )

    # router_logits = torch.empty((bs, num_experts), dtype=torch.float32, device=x.device)
    topk_weights = torch.empty((bs, topk), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((bs, topk), dtype=torch.int32, device=x.device)
    if bs == 0:
        return topk_weights, topk_ids

    is_correction_bias = correction_bias is not None
    stride_cb = correction_bias.stride(0) if is_correction_bias else 0

    max_warps = 16 if _is_hip else 32
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(hidden_dim),
        "BLOCK_SIZE_E": triton.next_power_of_2(num_experts),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), max_warps), 4
        ),
    }

    fused_moe_router_cudacore_kernel[(bs,)](
        x,
        router_weight,
        topk_weights,
        topk_ids,
        correction_bias,
        stride_xm=x.stride(0),
        stride_xk=x.stride(1),
        stride_wn=router_weight.stride(0),
        stride_wk=router_weight.stride(1),
        stride_cb=stride_cb,
        is_correction_bias=is_correction_bias,
        num_experts=num_experts,
        topk=topk,
        moe_softcapping=moe_softcapping,
        moe_renormalize=False,
        hidden_dim=hidden_dim,
        **config,
    )

    return topk_weights, topk_ids


@triton.jit
def fused_moe_router_tensorcore_kernel(
    a_ptr,  # input (bs, hidden_dim)
    b_ptr,  # input (num_experts, hidden_dim)
    topk_weights_ptr,  # output (bs, topk)
    topk_ids_ptr,  # output (bs, topk)
    bs: tl.int64,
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
    stride_am: tl.int64,
    stride_ak: tl.int64,
    stride_bn: tl.int64,
    stride_bk: tl.int64,
    stride_cb: tl.int64,
    dp_attn_workaround_flag: tl.constexpr,
):
    # 1. get block id
    pid = tl.program_id(axis=0).to(tl.int64)

    # 2. create pointers for the first block of A and B
    # 2.1. setup a_ptrs with offsets in m and k
    offs_m_1d = pid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_m = offs_m_1d[:, None]
    bs_mask = offs_m < bs
    offs_k = tl.arange(0, BLOCK_SIZE_K)[None, :].to(tl.int64)
    a_ptrs = a_ptr + (offs_m * stride_am + offs_k * stride_ak)

    # 2.2. setup b_ptrs with offsets in k and n.
    #      Note: b matrix is k-major.
    offs_n = tl.arange(0, BLOCK_SIZE_N)[:, None].to(tl.int64)
    expert_mask = offs_n < num_experts
    b_ptrs = b_ptr + (offs_n * stride_bn + offs_k * stride_bk)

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
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # 4. logit softcap
    if moe_softcapping == 0:
        logits_softcapped = acc
    else:
        # tanh is exactly 1 in fp32 beyond |x| = 20, and exp(40) cannot overflow to inf / inf
        logits_scaled = tl.minimum(tl.maximum(acc / moe_softcapping, -20.0), 20.0)
        exped = tl.exp(2 * logits_scaled)
        logits_softcapped = (exped - 1) / (exped + 1) * moe_softcapping

    # Add bias after softcapping
    arange_block_size_n = tl.arange(0, BLOCK_SIZE_N)[None, :]
    if is_correction_bias:
        bias = tl.load(
            correction_bias_ptr + arange_block_size_n.to(tl.int64) * stride_cb,
            mask=expert_mask.T,
            other=0.0,
        ).to(tl.float32)
        logits_softcapped = logits_softcapped + bias

    if dp_attn_workaround_flag:
        logits_softcapped = tl.where(
            logits_softcapped != logits_softcapped, -1e9, logits_softcapped
        )

    # 5. top1
    cond_top1 = arange_block_size_n < num_experts
    top1 = tl.argmax(tl.where(cond_top1, logits_softcapped, float("-inf")), axis=1)
    top1_v = tl.max(
        tl.where(cond_top1, logits_softcapped, float("-inf")), axis=1, keep_dims=True
    )
    top1_invsumexp = 1.0 / tl.sum(
        tl.where(cond_top1, tl.exp(logits_softcapped - top1_v), 0.0), axis=1
    )

    # 6. store top1 to output
    offs_top1 = offs_m_1d * topk
    top1_mask = offs_m_1d < bs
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
        offs_top2 = offs_m * topk + 1
        top2_mask = bs_mask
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
    bs, hidden_dim, num_experts = _validate_router_inputs(
        x, router_weight, topk, correction_bias
    )

    assert num_experts <= BLOCK_SIZE_N
    assert BLOCK_SIZE_N >= 16 and (BLOCK_SIZE_N & (BLOCK_SIZE_N - 1)) == 0
    assert hidden_dim % BLOCK_SIZE_K == 0
    assert topk <= 2

    topk_weights = torch.empty((bs, topk), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((bs, topk), dtype=torch.int32, device=x.device)
    if bs == 0:
        return topk_weights, topk_ids

    is_correction_bias = correction_bias is not None
    stride_cb = correction_bias.stride(0) if is_correction_bias else 0

    grid = (triton.cdiv(bs, BLOCK_SIZE_M) * triton.cdiv(num_experts, BLOCK_SIZE_N),)

    # TODO(ch-wan): temporary workaround for dp attention. We should support masked
    # router to skip padded tokens.
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    dp_attn_workaround_flag = is_dp_attention_enabled()

    fused_moe_router_tensorcore_kernel[grid](
        a_ptr=x,
        b_ptr=router_weight,
        topk_weights_ptr=topk_weights,
        topk_ids_ptr=topk_ids,
        bs=bs,
        num_experts=num_experts,
        topk=topk,
        moe_softcapping=moe_softcapping,
        moe_renormalize=False,
        K=hidden_dim,
        correction_bias_ptr=correction_bias,
        is_correction_bias=is_correction_bias,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        stride_am=x.stride(0),
        stride_ak=x.stride(1),
        stride_bn=router_weight.stride(0),
        stride_bk=router_weight.stride(1),
        stride_cb=stride_cb,
        dp_attn_workaround_flag=dp_attn_workaround_flag,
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
    bs, hidden_dim, num_experts = _validate_router_inputs(
        hidden_states, gating_output, topk, correction_bias
    )

    BLOCK_SIZE_M = 32

    BLOCK_SIZE_N = max(triton.next_power_of_2(num_experts), 16)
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
