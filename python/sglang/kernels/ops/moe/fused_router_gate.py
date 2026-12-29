# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Fused FP32-weight MoE router gate GEMM + biased sigmoid (grouped) top-k.

Targets SM90+ small-M decode batches (``1 <= M <= 64``) where ``MoEGate.weight``
is FP32 and ``hidden_states`` is BF16. Replaces the unfused
``hidden_states.float() -> F.linear -> biased_grouped_topk`` chain with a
16-way split-K TF32x3 GEMM (reading BF16 activations directly without
materializing an FP32 copy while preserving FP32 accuracy) followed by a fused
split-K reduction + biased sigmoid top-k.
"""

from __future__ import annotations

import functools
from typing import Tuple

import torch
import triton
import triton.language as tl

_MAX_TOKENS = 64
_SPLIT_K = 16
_BLOCK_E = 32
_BLOCK_K = 64
_RENORM_EPS = tl.constexpr(1e-20)


@functools.lru_cache(maxsize=None)
def _is_sm90_plus(device_index: int) -> bool:
    return torch.version.hip is None and torch.cuda.get_device_capability(
        device_index
    ) >= (9, 0)


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def can_use_fused_fp32_router_gate(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    *,
    top_k: int,
    num_expert_group: int = 1,
    topk_group: int = 1,
) -> bool:
    """Return True if the SM90+ fused FP32 router gate covers this call."""
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or hidden_states.stride(1) != 1
        or not (0 < hidden_states.shape[0] <= _MAX_TOKENS)
        or not _is_sm90_plus(hidden_states.device.index)
    ):
        return False
    if (
        not weight.is_cuda
        or weight.device != hidden_states.device
        or weight.dtype != torch.float32
        or weight.ndim != 2
        or not weight.is_contiguous()
    ):
        return False
    if (
        not correction_bias.is_cuda
        or correction_bias.device != hidden_states.device
        or correction_bias.ndim != 1
        or not correction_bias.is_contiguous()
        or correction_bias.dtype not in (torch.float32, torch.bfloat16)
    ):
        return False
    num_experts, hidden_size = weight.shape
    if (
        hidden_states.shape[1] != hidden_size
        or correction_bias.shape[0] != num_experts
        or not (32 <= num_experts <= 512 and num_experts % _BLOCK_E == 0)
        or hidden_size < _SPLIT_K * _BLOCK_K
        or hidden_size % (_SPLIT_K * _BLOCK_K) != 0
        or not _is_pow2(top_k)
        or not (1 <= top_k <= 8 and top_k <= num_experts)
    ):
        return False
    if num_expert_group == 1 and topk_group == 1:
        return True
    return (
        num_expert_group > 1
        and _is_pow2(num_experts)
        and _is_pow2(num_expert_group)
        and _is_pow2(topk_group)
        and num_experts % num_expert_group == 0
        and num_experts // num_expert_group >= 2
        and 1 <= topk_group < num_expert_group
        and topk_group * (num_experts // num_expert_group) >= top_k
    )


@triton.jit
def _fp32_to_ordered_u32(x):
    # Order NaN last (matching moe_fused_gate) and canonicalize -0.0 -> +0.0.
    x = tl.where(x == x, x, -1e30)
    x = tl.where(x == 0.0, 0.0, x)
    bits = x.to(tl.uint32, bitcast=True)
    sign_mask = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    return bits ^ sign_mask


@triton.jit
def _fp32_router_gemm_partial_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    stride_xm,
    stride_we,
    M,
    NUM_EXPERTS: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    mask_m = offs_m < M
    k_start = pid_s * K_PER_SPLIT

    acc = tl.zeros((BLOCK_M, BLOCK_E), dtype=tl.float32)
    for k_off in range(0, K_PER_SPLIT, BLOCK_K):
        offs_k = k_start + k_off + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(w_ptr + offs_e[:, None] * stride_we + offs_k[None, :])
        acc = tl.dot(x, tl.trans(w), acc, input_precision="tf32x3")

    part_base = pid_s * M * NUM_EXPERTS
    tl.store(
        part_ptr + part_base + offs_m[:, None] * NUM_EXPERTS + offs_e[None, :],
        acc,
        mask=mask_m[:, None],
    )


@triton.jit
def _fp32_router_reduce_topk_kernel(
    part_ptr,
    bias_ptr,
    weights_ptr,
    ids_ptr,
    M,
    routed_scaling_factor,
    NUM_EXPERTS: tl.constexpr,
    E_PAD: tl.constexpr,
    SPLIT_K: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_GROUP: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    RENORM: tl.constexpr,
):
    m = tl.program_id(0)
    offs_e = tl.arange(0, E_PAD)
    mask_e = offs_e < NUM_EXPERTS
    offs_s = tl.arange(0, SPLIT_K)

    part_ptrs = (
        part_ptr
        + offs_s[:, None] * (M * NUM_EXPERTS)
        + m * NUM_EXPERTS
        + offs_e[None, :]
    )
    logits = tl.sum(tl.load(part_ptrs, mask=mask_e[None, :], other=0.0), axis=0)

    scores = tl.sigmoid(logits)
    bias = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
    choice = tl.where(mask_e, scores + bias, float("-inf"))
    choice = tl.where(choice == choice, choice, -1e30)

    if NUM_GROUP > 1:
        E_PER_G: tl.constexpr = NUM_EXPERTS // NUM_GROUP
        choice_g = tl.reshape(choice, (NUM_GROUP, E_PER_G))
        top2 = tl.topk(choice_g, 2, dim=1)
        group_scores = tl.sum(top2, axis=1)
        g_idx = tl.arange(0, NUM_GROUP)
        g_key = (_fp32_to_ordered_u32(group_scores).to(tl.uint64) << 16) | (
            NUM_GROUP - 1 - g_idx
        ).to(tl.uint64)
        group_of_e = offs_e // E_PER_G
        if TOPK_GROUP == 1:
            top_g_id = (NUM_GROUP - 1 - (tl.max(g_key, axis=0) & 0xFFFF)).to(tl.int32)
            in_top_g = group_of_e == top_g_id
        else:
            top_g = tl.topk(g_key, TOPK_GROUP)
            top_g_ids = (NUM_GROUP - 1 - (top_g & 0xFFFF)).to(tl.int32)
            in_top_g = (
                tl.sum((group_of_e[:, None] == top_g_ids[None, :]).to(tl.int32), axis=1)
                > 0
            )
        choice = tl.where(in_top_g, choice, float("-inf"))

    key = (_fp32_to_ordered_u32(choice).to(tl.uint64) << 16) | (E_PAD - 1 - offs_e).to(
        tl.uint64
    )
    key = tl.where(mask_e, key, tl.zeros((E_PAD,), dtype=tl.uint64))
    if TOP_K == 1:
        top_id = (E_PAD - 1 - (tl.max(key, axis=0) & 0xFFFF)).to(tl.int32)
        w_sel = tl.sum(tl.where(offs_e == top_id, scores, 0.0), axis=0)
        if RENORM:
            w_sel = w_sel / (w_sel + _RENORM_EPS)
        tl.store(weights_ptr + m, w_sel * routed_scaling_factor)
        tl.store(ids_ptr + m, top_id)
    else:
        top_packed = tl.topk(key, TOP_K)
        top_ids = (E_PAD - 1 - (top_packed & 0xFFFF)).to(tl.int32)

        w_sel = tl.sum(
            tl.where(offs_e[:, None] == top_ids[None, :], scores[:, None], 0.0), axis=0
        )
        if RENORM:
            w_sel = w_sel / (tl.sum(w_sel, axis=0) + _RENORM_EPS)
        w_sel = w_sel * routed_scaling_factor

        offs_k = tl.arange(0, TOP_K)
        tl.store(weights_ptr + m * TOP_K + offs_k, w_sel)
        tl.store(ids_ptr + m * TOP_K + offs_k, top_ids)


def fused_fp32_router_gate(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    correction_bias: torch.Tensor,
    *,
    top_k: int,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32-weight router GEMM and biased sigmoid (grouped) top-k."""
    assert can_use_fused_fp32_router_gate(
        hidden_states,
        weight,
        correction_bias,
        top_k=top_k,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
    ), "Inputs do not satisfy fused_fp32_router_gate preconditions"
    m = hidden_states.shape[0]
    num_experts, hidden_size = weight.shape
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    k_per_split = hidden_size // _SPLIT_K

    part = torch.empty(
        (_SPLIT_K, m, num_experts), dtype=torch.float32, device=hidden_states.device
    )
    _fp32_router_gemm_partial_kernel[(num_experts // _BLOCK_E, _SPLIT_K)](
        hidden_states,
        weight,
        part,
        hidden_states.stride(0),
        weight.stride(0),
        m,
        NUM_EXPERTS=num_experts,
        K_PER_SPLIT=k_per_split,
        BLOCK_M=block_m,
        BLOCK_E=_BLOCK_E,
        BLOCK_K=_BLOCK_K,
        num_warps=4,
        num_stages=3,
    )

    topk_weights = torch.empty(
        (m, top_k), dtype=torch.float32, device=hidden_states.device
    )
    topk_ids = torch.empty((m, top_k), dtype=torch.int32, device=hidden_states.device)
    _fp32_router_reduce_topk_kernel[(m,)](
        part,
        correction_bias,
        topk_weights,
        topk_ids,
        m,
        float(routed_scaling_factor),
        NUM_EXPERTS=num_experts,
        E_PAD=triton.next_power_of_2(num_experts),
        SPLIT_K=_SPLIT_K,
        TOP_K=top_k,
        NUM_GROUP=num_expert_group,
        TOPK_GROUP=topk_group,
        RENORM=renormalize,
        num_warps=4,
    )
    return topk_weights, topk_ids
