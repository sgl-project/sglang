# SPDX-License-Identifier: Apache-2.0
"""SM120 indexed BF16 routed experts for small token batches (M = 1..16)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_TOP_K = 8
_MAX_EXPERTS = 256
_LOWM_MAX_TOKENS = 4
_MAX_TOKENS = 16
_HIDDEN_SIZE = 2048
_INTERMEDIATE_SIZE = 512

# Tuned on 188-SM RTX PRO 6000 Blackwell:
# Low-M (1..4):  (unroll_one, unroll_many, down_warps, down_unroll, policy, pdl_flags)
# Verify (5..16): (up_unroll, warp_limit, down_warps, down_unroll, policy, pdl_flags)
_LOWM_TACTIC = (8, 4, 8, 2, 1, 3)
_VERIFY_TACTIC = (4, 384, 8, 2, 1, 3)


@cache_once
def _jit_routed_bf16_sm120_module() -> Module:
    lowm_one, lowm_many, _, lowm_down_unroll, lowm_policy, _ = _LOWM_TACTIC
    ver_up_unroll, _, _, ver_down_unroll, ver_policy, _ = _VERIFY_TACTIC
    shape = f"{_HIDDEN_SIZE}, {_INTERMEDIATE_SIZE}"
    return load_jit(
        "routed_bf16_sm120",
        f"{_HIDDEN_SIZE}_{_INTERMEDIATE_SIZE}",
        cuda_files=["moe/routed_bf16_sm120.cuh"],
        cuda_wrappers=[
            (
                "gate_up_act_lowm",
                f"sglang::routed_bf16_sm120::gate_up_act_lowm<{shape}, {lowm_one}, {lowm_many}, {lowm_policy}>",
            ),
            (
                "down_combine_lowm",
                f"sglang::routed_bf16_sm120::down_combine_lowm<{shape}, {lowm_down_unroll}, {lowm_policy}>",
            ),
            (
                "gate_up_act_verify",
                f"sglang::routed_bf16_sm120::gate_up_act_verify<{shape}, {ver_up_unroll}, {ver_policy}>",
            ),
            (
                "down_combine_verify",
                f"sglang::routed_bf16_sm120::down_combine_verify<{shape}, {ver_down_unroll}, {ver_policy}>",
            ),
        ],
    )


def _aligned_bf16(tensor: torch.Tensor, shape: tuple[int, ...]) -> bool:
    return (
        tensor.shape == shape
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
        and not tensor.is_neg()
        and tensor.data_ptr() % 16 == 0
    )


def can_use_routed_bf16_sm120(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Return whether the SM120 indexed BF16 MoE kernels support these operands."""
    if not (
        hidden_states.is_cuda
        and current_arch().is_sm(12, 0)
        and not torch.compiler.is_compiling()
        and hidden_states.ndim == 2
        and w1.ndim == 3
        and w2.ndim == 3
    ):
        return False
    tokens = hidden_states.shape[0]
    num_experts = w1.shape[0]
    return (
        0 < tokens <= _MAX_TOKENS
        and 0 < num_experts <= _MAX_EXPERTS
        and hidden_states.device
        == w1.device
        == w2.device
        == topk_weights.device
        == topk_ids.device
        and _aligned_bf16(hidden_states, (tokens, _HIDDEN_SIZE))
        and _aligned_bf16(w1, (num_experts, 2 * _INTERMEDIATE_SIZE, _HIDDEN_SIZE))
        and _aligned_bf16(w2, (num_experts, _HIDDEN_SIZE, _INTERMEDIATE_SIZE))
        and topk_ids.shape == (tokens, _TOP_K)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and not topk_ids.is_neg()
        and topk_ids.data_ptr() % 4 == 0
        and topk_weights.shape == (tokens, _TOP_K)
        and topk_weights.dtype == torch.float32
        and topk_weights.is_contiguous()
        and not topk_weights.is_neg()
        and topk_weights.data_ptr() % 4 == 0
    )


def routed_bf16_sm120(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Weighted routed-expert sum for BF16 rows with int32 IDs and FP32 weights.

    Each row must contain distinct physical expert IDs in [0, w1.shape[0]);
    different rows may share experts. Preserves every BF16 rounding barrier of
    the Triton MoE path.
    """
    tokens = hidden_states.shape[0]
    act = torch.empty(
        (tokens * _TOP_K, _INTERMEDIATE_SIZE),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    out = hidden_states if inplace else torch.empty_like(hidden_states)
    module = _jit_routed_bf16_sm120_module()
    if tokens <= _LOWM_MAX_TOKENS:
        module.gate_up_act_lowm(hidden_states, topk_ids, w1, act, _LOWM_TACTIC[5])
        module.down_combine_lowm(
            act, topk_ids, topk_weights, w2, out, _LOWM_TACTIC[2], _LOWM_TACTIC[5]
        )
    else:
        module.gate_up_act_verify(
            hidden_states, topk_ids, w1, act, _VERIFY_TACTIC[1], _VERIFY_TACTIC[5]
        )
        module.down_combine_verify(
            act, topk_ids, topk_weights, w2, out, _VERIFY_TACTIC[2], _VERIFY_TACTIC[5]
        )
    return out
