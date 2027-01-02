# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/a6221a144af772fd1a68fe7e627935dc53e81738/vllm/model_executor/layers/fused_moe/fused_moe.py

"""Fused MoE kernel."""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch
import torch.nn.functional as F
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.activation.silu_and_mul_block_quant import (
    silu_and_mul_block_quant_two_group,
    silu_and_mul_quant_320,
)
from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
    _is_sm90,
    act_and_mul_triton,
    invoke_fused_moe_kernel,
    invoke_fused_moe_splitk_fp8_gemm1_swiglu_quant,
    moe_sum_reduce_triton,
    select_triton_moe_splitk_fp8,
    support_tensor_descriptor,
)
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.utils import (
    get_moe_padding_size,
    get_moe_runner_backend,
    route_dropped_experts_to_local,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_hip,
    is_mlu,
    is_musa,
    is_xpu,
)
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.custom_op import register_custom_op

from .fused_moe_triton_config import (
    get_config_dtype_str,
    get_moe_configs,
    try_get_optimal_moe_config,
)
from .moe_align_block_size import moe_align_block_size

if TYPE_CHECKING:
    from sglang.srt.layers.moe.topk import StandardTopKOutput

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_use_aiter = use_aiter()
_is_xpu = is_xpu()
_is_musa = is_musa()
_is_mlu = is_mlu()


if _is_cuda:
    from sgl_kernel import moe_sum_reduce

    from sglang.kernels.ops.activation.activation import (
        gelu_and_mul,
        gelu_tanh_and_mul,
        silu_and_mul,
        silu_and_mul_with_activation_rounding,
    )
    from sglang.kernels.ops.quantization.per_token_group_quant import (
        per_token_group_quant,
    )
elif _is_cpu and _is_cpu_amx_available:
    pass
elif _is_hip:
    from sgl_kernel import gelu_and_mul, gelu_tanh_and_mul, silu_and_mul

    if _use_aiter:
        try:
            from aiter import moe_sum
        except ImportError:
            raise ImportError("aiter is required when SGLANG_USE_AITER is set to True")
    # Note: vllm_ops is not needed for HIP when _use_aiter=False
    # because the code uses moe_sum_reduce_triton as fallback (line 619)
elif _is_xpu:
    from sgl_kernel import moe_sum_reduce, silu_and_mul
elif _is_musa:
    from sgl_kernel import moe_sum_reduce

    _silu_and_mul_musa = torch.nn.SwishGLU()

# Try to import vllm_ops for non-CUDA/HIP/XPU platforms
_has_vllm_ops = False
if not _is_cuda and not _is_hip and not _is_xpu and not _is_mlu:
    try:
        from vllm import _custom_ops as vllm_ops

        _has_vllm_ops = True
    except ImportError:
        # Fallback: vllm not available, will use native PyTorch implementations
        _has_vllm_ops = False

padding_size = get_moe_padding_size(_use_aiter)

logger = logging.getLogger(__name__)


def _validate_fused_swiglu_interleaved(
    *,
    activation: str,
    is_gated: bool,
    has_unsupported_gemm1_modifiers: bool,
    has_bias: bool,
    is_quantized: bool,
    apply_router_weight_on_input: bool,
    has_hooks: bool,
    dtype: torch.dtype,
) -> None:
    if not (
        activation == "silu"
        and is_gated
        and not has_unsupported_gemm1_modifiers
        and not has_bias
        and not is_quantized
        and not apply_router_weight_on_input
        and not has_hooks
        and dtype == torch.bfloat16
    ):
        raise ValueError(
            "fuse_swiglu_interleaved set on an incompatible fused_moe call"
        )


def _activation_row_filter(
    *,
    down_moe_use_tma: bool,
    filter_expert: bool,
    topk_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    block_size_m: int,
) -> Dict[str, Any]:
    """Row filter for the CUDA JIT gated activations; empty computes every row."""
    # HIP/XPU compute every row: the down kernel zeros filtered rows without
    # reading their input.
    if not _is_cuda or not (down_moe_use_tma or filter_expert):
        return {}
    if not down_moe_use_tma:
        return dict(expert_ids=topk_ids.view(-1), expert_step=1)
    # The TMA down buffer is sorted, block-padded and sized for the worst case;
    # compute only the rows the down GEMM reads.
    return dict(
        expert_ids=expert_ids,
        expert_step=block_size_m,
        sorted_token_ids=sorted_token_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        num_valid_tokens=topk_ids.numel(),
    )


def _use_moe_sum_reduce_torch_compile(num_tokens: int) -> bool:
    return num_tokens <= 32 and not is_batch_invariant_mode_enabled()


def _maybe_select_splitk_fp8(
    *,
    num_tokens: int,
    topk: int,
    num_experts: int,
    n_full: int,
    k: int,
    block_size_m: int,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    b1: Optional[torch.Tensor],
    a2_scale: Optional[torch.Tensor],
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    per_channel_quant: bool,
    block_shape: Optional[List[int]],
    w2_block_shape: Optional[List[int]],
    activation: str,
    is_gated: bool,
    apply_router_weight_on_input: bool,
    gemm1_alpha: Optional[float],
    gemm1_limit: Optional[float],
    hooks: Optional[Any],
    fuse_swiglu_interleaved: bool,
    a1_q: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    w2: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    scale_ue8m0: bool = False,
    paged_expert_info: Optional[Any] = None,
) -> int:
    """Return a Split-K factor > 1 when the FP8 block-128 Split-K decode path applies."""
    if not _is_cuda or not envs.SGLANG_ENABLE_TRITON_MOE_SPLITK_FP8.get():
        return 1
    if is_fp8_fnuz():
        return 1
    if paged_expert_info is not None:
        return 1
    if (
        is_batch_invariant_mode_enabled()
        or get_exec().deterministic.enable_deterministic_inference
    ):
        return 1
    if not (
        use_fp8_w8a8
        and not use_int8_w8a8
        and not use_int8_w8a16
        and not use_int4_w4a16
        and not per_channel_quant
        and block_shape is not None
        and len(block_shape) == 2
        and block_shape[0] == 128
        and block_shape[1] == 128
        and activation == "silu"
        and is_gated
        and b1 is None
        and a2_scale is None
        and not scale_ue8m0
        and w1.ndim == 3
        and w1.dtype == torch.float8_e4m3fn
        and w1.shape == (num_experts, n_full, k)
        and n_full % 256 == 0
        and k % 128 == 0
        and w1_scale is not None
        and w1_scale.ndim == 3
        and w1_scale.dtype == torch.float32
        and not getattr(w1_scale, "format_ue8m0", False)
        and w1_scale.shape == (num_experts, n_full // 128, k // 128)
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and not apply_router_weight_on_input
        and gemm1_alpha is None
        and gemm1_limit is None
        and hooks is None
        and not fuse_swiglu_interleaved
        and block_size_m <= 64
        and hidden_states.shape[1] == k
    ):
        return 1
    # Validate pre-quantized activation and scale layout.
    # Static activation scales without pre-quantized a1_q (a1_q is None and
    # a1_scale is not None) must not enter dynamic block-128 Split-K quant.
    if a1_q is None and a1_scale is not None:
        return 1
    if a1_q is not None:
        if not (
            a1_q.ndim == 2
            and a1_q.dtype == torch.float8_e4m3fn
            and a1_q.shape[0] >= num_tokens
            and a1_q.shape[1] == k
            and a1_scale is not None
        ):
            return 1
    if a1_scale is not None:
        if not (
            a1_scale.ndim == 2
            and a1_scale.dtype == torch.float32
            and not getattr(a1_scale, "format_ue8m0", False)
            and a1_scale.shape[0] >= num_tokens
            and a1_scale.shape[1] == k // 128
        ):
            return 1
    down_block_shape = w2_block_shape or block_shape
    if (
        down_block_shape is None
        or len(down_block_shape) != 2
        or down_block_shape[0] <= 0
        or down_block_shape[1] != 128
    ):
        return 1
    # Validate down-projection weights & scales when provided so GEMM2 can consume
    # our block-128 FP8 (intermediate_cache2, a2_scale) without format mismatch.
    if w2 is not None:
        if not (
            w2.ndim == 3
            and w2.dtype == torch.float8_e4m3fn
            and w2.shape[0] == num_experts
            and w2.shape[2] == n_full // 2
        ):
            return 1
    if w2_scale is not None:
        if not (
            w2_scale.ndim == 3
            and w2_scale.dtype == torch.float32
            and not getattr(w2_scale, "format_ue8m0", False)
            and w2_scale.shape[0] == num_experts
            and w2_scale.shape[2] == (n_full // 2) // 128
        ):
            return 1
        if w2 is not None:
            expected_w2_sn = (
                w2.shape[1] + down_block_shape[0] - 1
            ) // down_block_shape[0]
            if w2_scale.shape[1] != expected_w2_sn:
                return 1
    device_index = hidden_states.device.index or 0
    if not _is_sm90(device_index):
        return 1
    return select_triton_moe_splitk_fp8(
        num_tokens=num_tokens,
        top_k=topk,
        num_experts=num_experts,
        n_half=n_full // 2,
        k=k,
        block_size_n=64,
        device_index=device_index,
    )


@register_custom_op(mutates_args=["hidden_states"])
def inplace_fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    activation: str = "silu",
    is_gated: bool = True,
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[List[int]] = None,
    routed_scaling_factor: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    filter_expert: bool = True,
    swiglu_limit: Optional[float] = None,
    gate_up_interleaved: bool = True,
    a1_q: Optional[torch.Tensor] = None,
    fuse_swiglu_interleaved: bool = False,
    w2_block_shape: Optional[List[int]] = None,
    paged_expert_info: Optional[torch.Tensor] = None,
    scale_ue8m0: bool = False,
) -> None:
    fused_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        b1,
        b2,
        True,
        activation,
        is_gated,
        apply_router_weight_on_input,
        use_fp8_w8a8,
        use_int8_w8a8,
        use_int8_w8a16,
        use_int4_w4a16,
        per_channel_quant,
        w1_scale,
        w2_scale,
        w1_zp,
        w2_zp,
        a1_scale,
        a2_scale,
        block_shape,
        False,
        routed_scaling_factor,
        gemm1_alpha,
        gemm1_limit,
        filter_expert,
        swiglu_limit=swiglu_limit,
        gate_up_interleaved=gate_up_interleaved,
        a1_q=a1_q,
        fuse_swiglu_interleaved=fuse_swiglu_interleaved,
        w2_block_shape=w2_block_shape,
        paged_expert_info=paged_expert_info,
        scale_ue8m0=scale_ue8m0,
    )


def _outplace_fused_experts_fake(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    activation: str = "silu",
    is_gated: bool = True,
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[List[int]] = None,
    no_combine: bool = False,
    routed_scaling_factor: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    filter_expert: bool = True,
    swiglu_limit: Optional[float] = None,
    gate_up_interleaved: bool = True,
    a1_q: Optional[torch.Tensor] = None,
    fuse_swiglu_interleaved: bool = False,
    no_combine_keep_router_weight: bool = False,
    w2_block_shape: Optional[List[int]] = None,
    paged_expert_info: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if no_combine:
        return hidden_states.new_empty(
            (hidden_states.shape[0], topk_ids.shape[1], w2.shape[1])
        )
    return torch.empty_like(hidden_states)


@register_custom_op(fake_impl=_outplace_fused_experts_fake)
def outplace_fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    activation: str = "silu",
    is_gated: bool = True,
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[List[int]] = None,
    no_combine: bool = False,
    routed_scaling_factor: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    filter_expert: bool = True,
    swiglu_limit: Optional[float] = None,
    gate_up_interleaved: bool = True,
    a1_q: Optional[torch.Tensor] = None,
    fuse_swiglu_interleaved: bool = False,
    no_combine_keep_router_weight: bool = False,
    w2_block_shape: Optional[List[int]] = None,
    paged_expert_info: Optional[torch.Tensor] = None,
    scale_ue8m0: bool = False,
) -> torch.Tensor:
    return fused_experts_impl(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        b1,
        b2,
        False,
        activation,
        is_gated,
        apply_router_weight_on_input,
        use_fp8_w8a8,
        use_int8_w8a8,
        use_int8_w8a16,
        use_int4_w4a16,
        per_channel_quant,
        w1_scale,
        w2_scale,
        w1_zp,
        w2_zp,
        a1_scale,
        a2_scale,
        block_shape,
        no_combine=no_combine,
        routed_scaling_factor=routed_scaling_factor,
        gemm1_alpha=gemm1_alpha,
        gemm1_limit=gemm1_limit,
        filter_expert=filter_expert,
        swiglu_limit=swiglu_limit,
        gate_up_interleaved=gate_up_interleaved,
        a1_q=a1_q,
        fuse_swiglu_interleaved=fuse_swiglu_interleaved,
        no_combine_keep_router_weight=no_combine_keep_router_weight,
        w2_block_shape=w2_block_shape,
        paged_expert_info=paged_expert_info,
        scale_ue8m0=scale_ue8m0,
    )


def fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_output: StandardTopKOutput,
    moe_runner_config: MoeRunnerConfig,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[List[int]] = None,
    a1_q: Optional[torch.Tensor] = None,
    fuse_swiglu_interleaved: bool = False,
    w2_block_shape: Optional[List[int]] = None,
    paged_expert_info: Optional[torch.Tensor] = None,
    scale_ue8m0: bool = False,
):
    topk_weights, topk_ids, _ = topk_output
    filter_expert = (
        moe_runner_config.num_experts is None
        or moe_runner_config.num_experts != moe_runner_config.num_local_experts
    )
    if moe_runner_config.inplace:
        assert not moe_runner_config.no_combine, "no combine + inplace makes no sense"
        inplace_fused_experts(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            b1,
            b2,
            moe_runner_config.activation,
            moe_runner_config.is_gated,
            moe_runner_config.apply_router_weight_on_input,
            use_fp8_w8a8,
            use_int8_w8a8,
            use_int8_w8a16,
            use_int4_w4a16,
            per_channel_quant,
            w1_scale,
            w2_scale,
            w1_zp,
            w2_zp,
            a1_scale,
            a2_scale,
            block_shape,
            moe_runner_config.routed_scaling_factor,
            moe_runner_config.gemm1_alpha,
            moe_runner_config.gemm1_clamp_limit,
            filter_expert,
            swiglu_limit=moe_runner_config.swiglu_limit,
            gate_up_interleaved=moe_runner_config.gate_up_interleaved,
            a1_q=a1_q,
            fuse_swiglu_interleaved=fuse_swiglu_interleaved,
            w2_block_shape=w2_block_shape,
            paged_expert_info=paged_expert_info,
            scale_ue8m0=scale_ue8m0,
        )
        return hidden_states
    else:
        return outplace_fused_experts(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            b1,
            b2,
            moe_runner_config.activation,
            moe_runner_config.is_gated,
            moe_runner_config.apply_router_weight_on_input,
            use_fp8_w8a8,
            use_int8_w8a8,
            use_int8_w8a16,
            use_int4_w4a16,
            per_channel_quant,
            w1_scale,
            w2_scale,
            w1_zp,
            w2_zp,
            a1_scale,
            a2_scale,
            block_shape,
            no_combine=moe_runner_config.no_combine,
            routed_scaling_factor=moe_runner_config.routed_scaling_factor,
            gemm1_alpha=moe_runner_config.gemm1_alpha,
            gemm1_limit=moe_runner_config.gemm1_clamp_limit,
            filter_expert=filter_expert,
            swiglu_limit=moe_runner_config.swiglu_limit,
            gate_up_interleaved=moe_runner_config.gate_up_interleaved,
            a1_q=a1_q,
            fuse_swiglu_interleaved=fuse_swiglu_interleaved,
            no_combine_keep_router_weight=moe_runner_config.no_combine_keep_router_weight,
            w2_block_shape=w2_block_shape,
            paged_expert_info=paged_expert_info,
            scale_ue8m0=scale_ue8m0,
        )


@torch.compile
def moe_sum_reduce_torch_compile(x, out, routed_scaling_factor):
    torch.sum(x, dim=1, out=out)
    out.mul_(routed_scaling_factor)


@torch.compile
def _swiglu_silu_clamp_mul(x, gemm1_limit):
    gate, up = x.chunk(2, dim=-1)
    gate = F.silu(gate)
    gate = gate.clamp(min=None, max=gemm1_limit)
    up = up.clamp(min=-gemm1_limit, max=gemm1_limit)
    return gate * up


@torch.compile
def swiglu_gpt_oss_sigmoid_alpha(x, gemm1_alpha, gemm1_limit):
    # NOTE: This variant uses gemm1_alpha, unlike _swiglu_silu_clamp_mul.
    # At present, only GPT-OSS uses this variant.
    gate, up = x[..., ::2], x[..., 1::2]
    gate = gate.clamp(min=None, max=gemm1_limit)
    up = up.clamp(min=-gemm1_limit, max=gemm1_limit)
    return gate * torch.sigmoid(gate * gemm1_alpha) * (up + 1)


@torch.compile
def swiglu_no_interleaved_with_alpha_and_limit(x, gemm1_alpha, gemm1_limit):
    gate, up = x.chunk(2, dim=-1)
    gate = gate.clamp(min=None, max=gemm1_limit)
    up = up.clamp(min=-gemm1_limit, max=gemm1_limit)
    return gate * torch.sigmoid(gate * gemm1_alpha) * (up + 1)


@functools.lru_cache()
def _moe_support_tma():
    return not _is_mlu and support_tensor_descriptor()


def tuned_moe_configs_use_tma(w2: torch.Tensor) -> bool:
    """Whether a launch on the unquantized experts ``w2`` can use TMA: the device supports it and
    a tuned config of the up or the down kernel sets USE_TMA at some batch size."""
    if not _moe_support_tma():
        return False
    E, _, N = w2.shape
    dtype = get_config_dtype_str(dtype=w2.dtype)
    for down_moe in (False, True):
        configs = get_moe_configs(
            E, N, dtype, 0, 0, per_channel_quant=False, down_moe=down_moe
        )
        if any(config.get("USE_TMA", False) for config in (configs or {}).values()):
            return True
    return False


def _prepare_fused_moe_run(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    per_channel_quant: bool,
    block_shape: Optional[List[int]],
    w2_block_shape: Optional[List[int]] = None,
    has_zp: Optional[bool] = None,
    paged_expert_info: Optional[torch.Tensor] = None,
):
    """Resolve config, down_config, TMA flag, and aligned expert routing ids.

    Shared by ``fused_experts_impl`` and ``pre_permute_standard_to_triton`` so
    both paths compute alignment from the same source. ``has_zp``: whether
    either GEMM's weights have zero points (None: unknown).
    """
    padded_size = padding_size
    if not (use_fp8_w8a8 or use_int8_w8a8) or block_shape is not None or _use_aiter:
        padded_size = 0

    num_tokens = hidden_states.shape[0]
    E = w1.shape[0]
    # Paged experts, fused host copy: ids past w1's slots are experts in host memory.
    w1_info = paged_expert_info.info[0] if paged_expert_info is not None else None
    host_ids = w1_info["expert_slot"].numel() if w1_info else 0
    E += host_ids
    config_dtype = get_config_dtype_str(
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        dtype=hidden_states.dtype,
    )

    config, (down_config, _) = try_get_optimal_moe_config(
        w1.shape,
        (w2.shape[0], w2.shape[1], w2.shape[2] - padded_size),
        topk_ids.shape[1],
        config_dtype,
        num_tokens,
        block_shape=block_shape,
        per_channel_quant=per_channel_quant,
        return_down_config=True,
        has_zp=has_zp,
        device_index=hidden_states.device.index,
    )
    # Copy config to avoid mutating the lru_cached dict returned by
    # get_moe_configs; we pop USE_TMA below.
    config = dict(config)
    # Up-projection TMA is opt-in: only enabled when the up config file
    # explicitly carries "USE_TMA": true (produced by tuning). By default the
    # existing up config files do not contain this key, so existing users are
    # unaffected unless they re-tune with the updated script.
    up_tma_requested = config.pop("USE_TMA", False)
    # Config lookup does not include hidden size; TMA needs aligned outer strides.
    up_moe_use_tma = (
        _moe_support_tma()
        and up_tma_requested
        and all(stride * w1.element_size() % 16 == 0 for stride in w1.stride()[:-1])
    )
    if up_moe_use_tma:
        logger.warning_once(
            "Up MoE TMA is enabled (USE_TMA=true in the up-projection config). "
            "This requires a config produced by the updated tuning script. "
        )
    if w2_block_shape is not None:
        # The kernel applies one scale per K tile, so the down GEMM's tile must
        # not span w2's finer K blocks.
        down_config = dict(down_config or config)
        down_config["BLOCK_SIZE_K"] = min(
            down_config["BLOCK_SIZE_K"], w2_block_shape[1]
        )
    down_tma_requested = down_config is not None and down_config.pop("USE_TMA", False)
    down_moe_use_tma = _moe_support_tma() and down_tma_requested
    if down_moe_use_tma:
        logger.warning_once(
            "Down MoE TMA is enabled (USE_TMA=true in the down-projection config)."
        )

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, config["BLOCK_SIZE_M"], E
    )

    return (
        config,
        down_config,
        down_moe_use_tma,
        up_moe_use_tma,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
    )


def _fused_moe_kernel_sequence(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    config: Dict[str, Any],
    down_config: Optional[Dict[str, Any]],
    down_moe_use_tma: bool,
    up_moe_use_tma: bool,
    *,
    b1: Optional[torch.Tensor],
    b2: Optional[torch.Tensor],
    use_fp8_w8a8: bool,
    use_int8_w8a8: bool,
    use_int8_w8a16: bool,
    use_int4_w4a16: bool,
    per_channel_quant: bool,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    w1_zp: Optional[torch.Tensor],
    w2_zp: Optional[torch.Tensor],
    a1_scale: Optional[torch.Tensor],
    a2_scale: Optional[torch.Tensor],
    block_shape: Optional[List[int]],
    activation: str,
    is_gated: bool,
    no_combine: bool,
    inplace: bool,
    apply_router_weight_on_input: bool,
    routed_scaling_factor: Optional[float],
    gemm1_alpha: Optional[float],
    gemm1_limit: Optional[float],
    filter_expert: bool,
    hooks: Optional[Any] = None,
    swiglu_limit: Optional[float] = None,
    gate_up_interleaved: bool = True,
    a1_q: Optional[torch.Tensor] = None,
    fuse_swiglu_interleaved: bool = False,
    defer_sum: bool = False,
    no_combine_keep_router_weight: bool = False,
    w2_block_shape: Optional[List[int]] = None,
    paged_expert_info: Optional[torch.Tensor] = None,
    scale_ue8m0: bool = False,
) -> torch.Tensor:
    """Run the MoE kernel/activation/kernel/combine sequence in a single shot.

    Inputs are already aligned and the block-size config is already resolved.
    Supports optional LoRA hooks that fire between the two kernels and before
    combine. Returns ``out_hidden_states``. With ``defer_sum``, return the
    routing-weighted ``[tokens, top_k, hidden]`` GEMM2 outputs instead; the
    caller owns the expert sum, ``routed_scaling_factor`` and any TP reduction.

    ``a1_q`` (SGLANG_OPT_MOE_QUANT_ONCE): optional pre-quantized fp8 view of
    ``hidden_states`` for the gate-up GEMM (per-token-group ``block_shape[1]``
    quant, ``a1_scale`` holds the matching scales, rows may exceed
    ``num_tokens`` due to 4-row padding). ``hidden_states`` stays bf16 and is
    still used for output dtype/shape and the inplace combine.
    """
    if defer_sum:
        assert not (no_combine or inplace or apply_router_weight_on_input)
        assert hooks is None
        assert not any((use_fp8_w8a8, use_int8_w8a8, use_int8_w8a16, use_int4_w4a16))
    num_tokens = hidden_states.shape[0]
    E, N, _ = w1.shape
    topk = topk_ids.shape[1]
    compute_type = tl.bfloat16 if hidden_states.dtype == torch.bfloat16 else tl.float16

    # LoRA hooks consume and update route-major intermediate buffers. The TMA
    # down path keeps those buffers in expert-sorted, block-padded order, which
    # is incompatible with the hook contract.
    if hooks and (hooks.after_gate_up is not None or hooks.after_down is not None):
        down_moe_use_tma = False

    if a1_q is not None:
        assert (
            use_fp8_w8a8
            and block_shape is not None
            and a1_scale is not None
            and a1_q.dtype == torch.float8_e4m3fn
            and a1_q.is_contiguous()
            and a1_q.shape[0] >= num_tokens
            and a1_q.shape[1] == hidden_states.shape[1]
        ), "a1_q requires block-wise fp8 with matching pre-quantized activation"

    padded_tokens = (
        min(num_tokens * topk, E + 1) * (config["BLOCK_SIZE_M"] - 1)
        if down_moe_use_tma
        else 0
    )
    total_tokens = num_tokens * topk + padded_tokens

    if no_combine:
        assert not inplace
        out_hidden_states = torch.empty(
            (num_tokens, topk, w2.shape[1]),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
    elif inplace:
        out_hidden_states = hidden_states
    elif defer_sum:
        # GEMM2 writes the per-expert outputs to intermediate_cache3 instead.
        out_hidden_states = None
    else:
        # Allocate the MoE output in the NCCL symmetric memory pool when symmetric
        # allocation is required, so the downstream all-reduce takes the low-latency
        # symmetric path. Only this output enters the pool; the intermediate caches
        # below stay on the default allocator to bound pool occupancy.
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            out_hidden_states = torch.empty_like(hidden_states)

    use_fused_moe_sum_all_reduce = (
        get_exec().moe.enable_fused_moe_sum_all_reduce
        and (not no_combine)
        and (not defer_sum)
        and (topk > 2)
        and (not use_int8_w8a16)
        and (not use_int4_w4a16)
        and (not (hooks and hooks.after_down is not None))
    )

    w1_info, w2_info = (
        paged_expert_info.info if paged_expert_info is not None else (None, None)
    )
    split_k_fp8 = _maybe_select_splitk_fp8(
        num_tokens=num_tokens,
        topk=topk,
        num_experts=E,
        n_full=N,
        k=w1.shape[2],
        block_size_m=config["BLOCK_SIZE_M"],
        hidden_states=hidden_states,
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        b1=b1,
        a1_q=a1_q,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
        w2_block_shape=w2_block_shape,
        activation=activation,
        is_gated=is_gated,
        apply_router_weight_on_input=apply_router_weight_on_input,
        gemm1_alpha=gemm1_alpha,
        gemm1_limit=gemm1_limit,
        hooks=hooks,
        fuse_swiglu_interleaved=fuse_swiglu_interleaved,
        scale_ue8m0=scale_ue8m0,
        paged_expert_info=paged_expert_info,
    )

    if split_k_fp8 > 1:
        intermediate_cache1 = None
        intermediate_cache2, a2_scale = invoke_fused_moe_splitk_fp8_gemm1_swiglu_quant(
            a1_q if a1_q is not None else hidden_states,
            w1,
            a1_scale,
            w1_scale,
            topk_ids,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk,
            config,
            total_tokens,
            split_k_fp8,
            c_sorted=down_moe_use_tma,
            filter_expert=filter_expert,
            swiglu_limit=swiglu_limit,
            scale_ue8m0=scale_ue8m0,
        )
    else:
        if fuse_swiglu_interleaved:
            _validate_fused_swiglu_interleaved(
                activation=activation,
                is_gated=is_gated,
                # Neither set means plain silu, both set means swiglu(alpha, limit);
                # the epilogue has no form for limit without alpha.
                has_unsupported_gemm1_modifiers=(
                    (gemm1_alpha is None) != (gemm1_limit is None)
                    or swiglu_limit is not None
                ),
                has_bias=b1 is not None,
                is_quantized=any(
                    (use_fp8_w8a8, use_int8_w8a8, use_int8_w8a16, use_int4_w4a16)
                ),
                apply_router_weight_on_input=apply_router_weight_on_input,
                has_hooks=hooks is not None,
                dtype=hidden_states.dtype,
            )
            intermediate_cache1 = None
            gemm1_out = intermediate_cache2 = torch.empty(
                (total_tokens, N // 2),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        else:
            gemm1_out = intermediate_cache1 = torch.empty(
                (total_tokens, N),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )

        invoke_fused_moe_kernel(
            a1_q if a1_q is not None else hidden_states,
            w1,
            b1,
            gemm1_out,
            a1_scale,
            w1_scale,
            w1_zp,
            topk_weights,
            topk_ids,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            apply_router_weight_on_input,
            topk,
            config,
            compute_type=compute_type,
            use_fp8_w8a8=use_fp8_w8a8,
            use_int8_w8a8=use_int8_w8a8,
            use_int8_w8a16=use_int8_w8a16,
            use_int4_w4a16=use_int4_w4a16,
            per_channel_quant=per_channel_quant,
            block_shape=block_shape,
            c_sorted=down_moe_use_tma,
            b_use_tma=up_moe_use_tma,
            filter_expert=filter_expert,
            fuse_swiglu=fuse_swiglu_interleaved,
            swiglu_alpha=gemm1_alpha,
            swiglu_limit=gemm1_limit,
            paged_expert_info=w1_info,
        )

    if hooks and hooks.after_gate_up:
        # Hooks expect intermediate_cache1 shaped (num_tokens, topk, N); the
        # underlying buffer is laid out as (total_tokens, N) where
        # total_tokens = num_tokens * topk (+ TMA padding). Slice off any
        # padding and reshape for the hook, which writes in-place on the view.
        hooks.after_gate_up(
            hidden_states,
            intermediate_cache1[: num_tokens * topk].view(num_tokens, topk, N),
            topk_weights,
            topk_ids,
        )

    # The fused FP8 tail activation quantizes GEMM2's input (a2), so it must
    # match GEMM2's K block (down_block_shape), not GEMM1's block_shape.
    down_block_shape = w2_block_shape or block_shape
    # Count routed rows before TMA padding so padding cannot promote decode
    # batches into the prefill path.
    fuse_clamped_fp8 = (
        swiglu_limit == 10.0
        and _is_cuda
        and is_gated
        and activation == "silu"
        and gemm1_alpha is None
        and gemm1_limit is None
        and not fuse_swiglu_interleaved
        and not filter_expert
        and hooks is None
        and not is_batch_invariant_mode_enabled()
        and hidden_states.dtype == torch.bfloat16
        and use_fp8_w8a8
        and w2.dtype == torch.float8_e4m3fn
        and down_block_shape is not None
        and tuple(down_block_shape) == (128, 128)
        and a2_scale is None
        and N == 1024
        and 8192 <= num_tokens * topk <= 294912
    )
    fuse_320 = (
        N == 640
        and _is_cuda
        and hidden_states.dtype == torch.bfloat16
        and gemm1_limit is None
        and not filter_expert
        and not down_moe_use_tma
        and down_block_shape is not None
        and tuple(down_block_shape) == (128, 128)
        and w2.shape == (513, 4096, 320)
        and current_arch().is_sm(10, 3)
    )
    use_native_fused_fp8_tail = (
        split_k_fp8 == 1
        and not is_batch_invariant_mode_enabled()
        and not fuse_swiglu_interleaved
        and activation == "silu"
        and is_gated
        and gemm1_alpha is None
        and _is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and use_fp8_w8a8
        and down_block_shape is not None
        and len(down_block_shape) == 2
        and down_block_shape[1] == 128
        and a2_scale is None
        and swiglu_limit is None
        and hooks is None
        and (128 < N // 2 < 256 or fuse_320)
        and (N // 2) % 16 == 0
    )
    if not fuse_swiglu_interleaved and split_k_fp8 == 1:
        intermediate_cache2 = (
            None
            if use_native_fused_fp8_tail or fuse_clamped_fp8
            else torch.empty(
                (total_tokens, N // 2),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        )

    row_filter = (
        {}
        if split_k_fp8 > 1
        else _activation_row_filter(
            down_moe_use_tma=down_moe_use_tma,
            filter_expert=filter_expert,
            topk_ids=topk_ids,
            expert_ids=expert_ids,
            sorted_token_ids=sorted_token_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            block_size_m=config["BLOCK_SIZE_M"],
        )
    )

    # Activation function with multiplication
    if fuse_swiglu_interleaved or split_k_fp8 > 1:
        # silu(gate) * up (and FP8 block-128 quant for Split-K) was already applied.
        pass
    elif activation == "silu_rounded" and is_gated:
        if _is_cuda:
            silu_and_mul_with_activation_rounding(
                intermediate_cache1.view(-1, N), intermediate_cache2
            )
        else:
            gate, up = intermediate_cache1.view(-1, N).chunk(2, dim=-1)
            intermediate_cache2.copy_(F.silu(gate) * up)
    elif activation == "silu" and is_gated:
        # - gemm1_alpha != None: GPT-OSS-style swiglu(alpha, limit)
        # - gemm1_alpha == None and gemm1_limit != None: silu+clamp+mul(limit-only)
        # - swiglu_limit != None: DeepSeek V4 swiglu clamp + silu_and_mul (CUDA/HIP only)
        if gemm1_alpha is not None:
            assert gemm1_limit is not None
            if gate_up_interleaved:
                intermediate_cache2 = swiglu_gpt_oss_sigmoid_alpha(
                    intermediate_cache1.view(-1, N),
                    gemm1_alpha,
                    gemm1_limit,
                )
            else:
                intermediate_cache2 = swiglu_no_interleaved_with_alpha_and_limit(
                    intermediate_cache1.view(-1, N),
                    gemm1_alpha,
                    gemm1_limit,
                )
        elif fuse_clamped_fp8:
            from sglang.kernels.ops.activation.silu_and_mul_clamp import (
                silu_and_mul_contig_post_quant,
            )

            # GEMM2 consumes prequantized rows with one FP32 scale per group.
            width = N // 2
            group_size = down_block_shape[1]
            intermediate_cache2 = intermediate_cache1.new_empty(
                (total_tokens, width), dtype=torch.float8_e4m3fn
            )
            a2_scale = intermediate_cache1.new_empty(
                (total_tokens, width // group_size), dtype=torch.float32
            )
            silu_and_mul_contig_post_quant(
                intermediate_cache1,
                intermediate_cache2,
                a2_scale,
                group_size,
                swiglu_limit=swiglu_limit,
                round_to_bf16=True,
                rows_per_cta=4,
            )
        elif use_native_fused_fp8_tail and fuse_320:
            intermediate_cache2, a2_scale = silu_and_mul_quant_320(
                intermediate_cache1.view(-1, N)
            )
        elif use_native_fused_fp8_tail:
            intermediate_cache2, a2_scale = silu_and_mul_block_quant_two_group(
                intermediate_cache1.view(-1, N),
                down_block_shape[1],
                expert_ids=(
                    (expert_ids if down_moe_use_tma else topk_ids.view(-1))
                    if filter_expert
                    else None
                ),
                expert_step=config["BLOCK_SIZE_M"] if down_moe_use_tma else 1,
                routed_limit=gemm1_limit,
            )
        elif gemm1_limit is not None:
            intermediate_cache2 = _swiglu_silu_clamp_mul(
                intermediate_cache1.view(-1, N), gemm1_limit
            )
        elif swiglu_limit is not None:
            # DeepSeek V4: swiglu clamp before silu_and_mul.
            # Two paths gated by SGLANG_OPT_SWIGLU_CLAMP_FUSION:
            #   fusion=True: clamp fused into act_and_mul_triton or silu_and_mul_clamp
            #   fusion=False: explicit clamp_ on intermediate_cache1 (path checker)
            assert swiglu_limit == 10
            assert intermediate_cache1.shape == (total_tokens, N)
            assert _is_cuda or _is_hip or _is_xpu, (
                "DeepSeek V4 only supports CUDA/HIP/XPU downstream"
            )

            swiglu_limit_for_triton: Optional[float] = None
            swiglu_limit_for_silu_and_mul_clamp: Optional[float] = None

            if filter_expert:
                swiglu_limit_for_triton = swiglu_limit
            else:
                assert _is_cuda or _is_xpu, (
                    "fused silu_and_mul_clamp kernel is CUDA/XPU only; HIP must disable SWIGLU_CLAMP_FUSION"
                )
                swiglu_limit_for_silu_and_mul_clamp = swiglu_limit

            if not filter_expert:
                if swiglu_limit_for_silu_and_mul_clamp is not None:
                    from sglang.kernels.ops.activation.silu_and_mul_clamp import (
                        silu_and_mul_clamp,
                    )

                    silu_and_mul_clamp(
                        intermediate_cache1.view(-1, N),
                        intermediate_cache2,
                        swiglu_limit_for_silu_and_mul_clamp,
                    )
                else:
                    silu_and_mul(intermediate_cache1.view(-1, N), intermediate_cache2)
            else:
                act_and_mul_triton(
                    intermediate_cache1.view(-1, N),
                    intermediate_cache2,
                    config,
                    topk_ids,
                    expert_ids,
                    down_moe_use_tma,
                    activation,
                    swiglu_limit=swiglu_limit_for_triton,
                )
        elif _is_cuda or _is_hip or _is_xpu:
            silu_and_mul(
                intermediate_cache1.view(-1, N), intermediate_cache2, **row_filter
            )
        elif _is_musa:
            intermediate_cache2 = _silu_and_mul_musa(intermediate_cache1.view(-1, N))
        elif _is_mlu:
            gate, up = intermediate_cache1.chunk(2, dim=-1)
            torch.mul(F.silu(gate), up, out=intermediate_cache2)
            del gate, up, gemm1_out
        else:
            if _has_vllm_ops:
                vllm_ops.silu_and_mul(
                    intermediate_cache2, intermediate_cache1.view(-1, N)
                )
            else:
                # Fallback: native PyTorch silu_and_mul
                x = intermediate_cache1.view(-1, N)
                d = x.shape[-1] // 2
                intermediate_cache2.copy_(F.silu(x[..., :d]) * x[..., d:])
    elif activation == "situ" and is_gated:
        d = N // 2
        x = intermediate_cache1.view(-1, N)
        gate = x[..., :d].float()
        up = x[..., d:].float()
        situ_beta = gemm1_alpha if gemm1_alpha is not None else 4.0
        gate = situ_beta * torch.tanh(gate / situ_beta) * torch.sigmoid(gate)
        situ_linear_beta = gemm1_limit
        if situ_linear_beta is not None:
            up = situ_linear_beta * torch.tanh(up / situ_linear_beta)
        intermediate_cache2.copy_((gate * up).to(intermediate_cache1.dtype))
    elif activation in ("gelu", "gelu_tanh") and is_gated:
        assert gemm1_alpha is None, "gemm1_alpha is not supported for gelu"
        assert gemm1_limit is None, "gemm1_limit is not supported for gelu"
        if _is_cuda or _is_hip:
            activation_fn = (
                gelu_tanh_and_mul if activation == "gelu_tanh" else gelu_and_mul
            )
            activation_fn(
                intermediate_cache1.view(-1, N), intermediate_cache2, **row_filter
            )
        else:
            if _has_vllm_ops:
                getattr(vllm_ops, f"{activation}_and_mul")(
                    intermediate_cache2, intermediate_cache1.view(-1, N)
                )
            else:
                # Fallback: native PyTorch gelu_and_mul
                x = intermediate_cache1.view(-1, N)
                d = x.shape[-1] // 2
                intermediate_cache2.copy_(
                    F.gelu(
                        x[..., :d],
                        approximate="tanh" if activation == "gelu_tanh" else "none",
                    )
                    * x[..., d:]
                )
    # Activation function without multiplication
    elif activation == "silu" and not is_gated:
        intermediate_cache2 = F.silu(intermediate_cache1.view(-1, N))
    elif activation == "gelu" and not is_gated:
        intermediate_cache2 = F.gelu(intermediate_cache1.view(-1, N))
    elif activation == "relu2" and not is_gated:
        gemm1_out = intermediate_cache1.view(-1, N)
        if gemm1_limit is not None:
            # Nemotron Shortcut: relu(c * tanh(x / c))^2, the soft clamp taken in FP32.
            gemm1_out = (gemm1_limit * torch.tanh(gemm1_out.float() / gemm1_limit)).to(
                gemm1_out.dtype
            )
        intermediate_cache2 = torch.square(F.relu(gemm1_out))
    else:
        raise ValueError(f"Unsupported activation: {activation=}, with {is_gated=}")

    del intermediate_cache1

    # LoRA hooks force the second kernel to write to intermediate_cache3 so
    # hooks.after_down can inspect/modify it before reduction. Non-unit routed
    # scaling also needs the intermediate because the reduction applies it.
    _use_intermediate = defer_sum or (
        not no_combine
        and (topk != 1 or hooks or routed_scaling_factor not in (None, 1.0))
    )
    if _is_mlu and not no_combine and not _use_intermediate:
        # GEMM2 writes directly to the output. Combine only needs its top-1 shape.
        intermediate_cache3 = out_hidden_states.unsqueeze(1)
    else:
        intermediate_cache3 = torch.empty(
            (num_tokens, topk, w2.shape[1]),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    out_slice = None
    if use_fused_moe_sum_all_reduce:
        out_slice = out_hidden_states
        out_slice.zero_()

    if (
        _is_cuda
        and down_moe_use_tma
        and use_fp8_w8a8
        and down_block_shape is not None
        and a2_scale is None
        and intermediate_cache2.shape[-1] != down_block_shape[1]
    ):
        # Same quant the down call would run, restricted to the rows the down
        # GEMM reads; a single whole-row group keeps that call's per-token kernel.
        intermediate_cache2, a2_scale = per_token_group_quant(
            intermediate_cache2,
            group_size=down_block_shape[1],
            sorted_token_ids=sorted_token_ids,
            num_tokens_post_padded=num_tokens_post_padded,
            num_valid_tokens=topk_ids.numel(),
        )

    invoke_fused_moe_kernel(
        intermediate_cache2,
        w2,
        b2,
        (
            out_slice
            if use_fused_moe_sum_all_reduce
            else (
                intermediate_cache3
                if _use_intermediate
                else out_hidden_states.unsqueeze(0)
            )
        ),
        a2_scale,
        w2_scale,
        w2_zp,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        not apply_router_weight_on_input
        and (not no_combine or no_combine_keep_router_weight),
        1,
        down_config or config,
        compute_type=compute_type,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        per_channel_quant=per_channel_quant,
        block_shape=down_block_shape,
        a_use_tma=down_moe_use_tma,
        b_use_tma=down_moe_use_tma,
        filter_expert=filter_expert,
        fuse_sum_all_reduce=use_fused_moe_sum_all_reduce,
        router_topk=topk,
        paged_expert_info=w2_info,
    )

    if hooks and hooks.after_down:
        hooks.after_down(
            intermediate_cache2, intermediate_cache3, topk_weights, topk_ids
        )

    del intermediate_cache2

    if defer_sum:
        # Keep routing multiplication inside GEMM2, including its BF16 output
        # rounding. The consumer owns the FP32 sum and routed scaling.
        return intermediate_cache3

    return moe_combine_topk(
        intermediate_cache3=intermediate_cache3,
        out_hidden_states=out_hidden_states,
        routed_scaling_factor=routed_scaling_factor,
        no_combine=no_combine,
        use_fused_moe_sum_all_reduce=use_fused_moe_sum_all_reduce,
        out_slice=out_slice,
        _use_intermediate=_use_intermediate,
    )


def moe_combine_topk(
    intermediate_cache3: torch.Tensor,
    out_hidden_states: torch.Tensor,
    routed_scaling_factor: Optional[float],
    no_combine: bool = False,
    use_fused_moe_sum_all_reduce: bool = False,
    out_slice: Optional[torch.Tensor] = None,
    _use_intermediate: bool = True,
) -> torch.Tensor:
    """Sum the routed-weighted ``[num_tokens, topk, hidden]`` expert outputs into
    ``out_hidden_states`` (the tail of ``_fused_moe_kernel_sequence``)."""
    num_tokens, topk = intermediate_cache3.shape[:2]

    if routed_scaling_factor is None:
        routed_scaling_factor = 1.0

    if no_combine:
        pass
    elif use_fused_moe_sum_all_reduce:
        if routed_scaling_factor != 1.0 and not _use_aiter:
            assert out_slice is not None
            out_slice.mul_(routed_scaling_factor)
    elif _is_cuda or _is_musa:
        if topk == 1 and routed_scaling_factor == 1.0 and not _use_intermediate:
            pass  # we wrote directly into out_hidden_states
        elif topk == 2 and routed_scaling_factor == 1.0:
            torch.add(
                intermediate_cache3[:, 0],
                intermediate_cache3[:, 1],
                out=out_hidden_states,
            ).squeeze(dim=1)
        else:
            # According to micro benchmark results, torch.compile can get better performance for small token.
            if _use_moe_sum_reduce_torch_compile(num_tokens):
                if is_arch_support_pdl():
                    moe_sum_reduce_triton(
                        intermediate_cache3.view(*intermediate_cache3.shape),
                        out_hidden_states,
                        routed_scaling_factor,
                    )
                else:
                    moe_sum_reduce_torch_compile(
                        intermediate_cache3.view(*intermediate_cache3.shape),
                        out_hidden_states,
                        routed_scaling_factor,
                    )
            else:
                moe_sum_reduce(
                    intermediate_cache3.view(*intermediate_cache3.shape),
                    out_hidden_states,
                    routed_scaling_factor,
                )
    elif _is_hip:
        if topk == 1 and routed_scaling_factor == 1.0 and not _use_intermediate:
            pass  # we wrote directly into out_hidden_states
        elif _use_aiter:
            moe_sum(
                intermediate_cache3.view(*intermediate_cache3.shape),
                out_hidden_states,
            )
        else:
            # According to micro benchmark results, torch.compile can get better performance for small token.
            if _use_moe_sum_reduce_torch_compile(num_tokens):
                moe_sum_reduce_torch_compile(
                    intermediate_cache3.view(*intermediate_cache3.shape),
                    out_hidden_states,
                    routed_scaling_factor,
                )
            else:
                moe_sum_reduce_triton(
                    intermediate_cache3.view(*intermediate_cache3.shape),
                    out_hidden_states,
                    routed_scaling_factor,
                )
    elif _is_xpu:
        if topk == 1 and routed_scaling_factor == 1.0 and not _use_intermediate:
            pass  # we wrote directly into out_hidden_states
        else:
            moe_sum_reduce(
                intermediate_cache3.view(*intermediate_cache3.shape),
                out_hidden_states,
                routed_scaling_factor,
            )
    elif (
        _is_mlu and topk == 1 and routed_scaling_factor == 1.0 and not _use_intermediate
    ):
        pass  # GEMM2 wrote directly into out_hidden_states.
    elif (
        _is_mlu
        and routed_scaling_factor == 1.0
        and intermediate_cache3.dtype == torch.bfloat16
    ):
        torch.sum(intermediate_cache3, dim=1, out=out_hidden_states)
    else:
        if _has_vllm_ops:
            vllm_ops.moe_sum(
                intermediate_cache3.view(*intermediate_cache3.shape),
                out_hidden_states,
            )
        else:
            # Fallback: use triton moe_sum_reduce when vllm is not available
            moe_sum_reduce_triton(
                intermediate_cache3.view(*intermediate_cache3.shape),
                out_hidden_states,
                routed_scaling_factor,
            )

    del intermediate_cache3

    return out_hidden_states


def fused_experts_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    inplace: bool = False,
    activation: str = "silu",
    is_gated: bool = True,
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[List[int]] = None,
    no_combine: bool = False,
    routed_scaling_factor: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    filter_expert: bool = True,
    swiglu_limit: Optional[float] = None,
    gate_up_interleaved: bool = True,
    a1_q: Optional[torch.Tensor] = None,
    fuse_swiglu_interleaved: bool = False,
    defer_sum: bool = False,
    no_combine_keep_router_weight: bool = False,
    w2_block_shape: Optional[List[int]] = None,
    paged_expert_info: Optional[torch.Tensor] = None,
    scale_ue8m0: bool = False,
):
    padded_size = padding_size
    if not (use_fp8_w8a8 or use_int8_w8a8) or block_shape is not None or _use_aiter:
        padded_size = 0

    # Check constraints.
    if use_int4_w4a16:
        assert hidden_states.shape[1] // 2 == w1.shape[2], "Hidden size mismatch"
    else:
        assert hidden_states.shape[1] == w1.shape[2] - padded_size, (
            "Hidden size mismatch"
        )
    assert topk_weights.shape == topk_ids.shape, "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float32, torch.float16, torch.bfloat16]

    (
        config,
        down_config,
        down_moe_use_tma,
        up_moe_use_tma,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
    ) = _prepare_fused_moe_run(
        hidden_states,
        w1,
        w2,
        topk_ids,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        per_channel_quant=per_channel_quant,
        block_shape=block_shape,
        w2_block_shape=w2_block_shape,
        has_zp=w1_zp is not None or w2_zp is not None,
        paged_expert_info=paged_expert_info,
    )

    return _fused_moe_kernel_sequence(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        config,
        down_config,
        down_moe_use_tma,
        up_moe_use_tma,
        b1=b1,
        b2=b2,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        per_channel_quant=per_channel_quant,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_zp=w1_zp,
        w2_zp=w2_zp,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        activation=activation,
        is_gated=is_gated,
        no_combine=no_combine,
        inplace=inplace,
        apply_router_weight_on_input=apply_router_weight_on_input,
        routed_scaling_factor=routed_scaling_factor,
        gemm1_alpha=gemm1_alpha,
        gemm1_limit=gemm1_limit,
        filter_expert=filter_expert,
        hooks=None,
        swiglu_limit=swiglu_limit,
        gate_up_interleaved=gate_up_interleaved,
        a1_q=a1_q,
        fuse_swiglu_interleaved=fuse_swiglu_interleaved,
        defer_sum=defer_sum,
        no_combine_keep_router_weight=no_combine_keep_router_weight,
        w2_block_shape=w2_block_shape,
        paged_expert_info=paged_expert_info,
        scale_ue8m0=scale_ue8m0,
    )


def fused_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_output: StandardTopKOutput,
    moe_runner_config: MoeRunnerConfig = MoeRunnerConfig(),
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[List[int]] = None,
    scale_ue8m0: bool = False,
) -> torch.Tensor:
    """
    This function computes a Mixture of Experts (MoE) layer using two sets of
    weights, w1 and w2, and top-k gating mechanism.

    Parameters:
    - hidden_states (torch.Tensor): The input tensor to the MoE layer.
    - w1 (torch.Tensor): The first set of expert weights.
    - w2 (torch.Tensor): The second set of expert weights.
    - topk_output (StandardTopKOutput): The top-k output of the experts.
    - moe_runner_config (MoeRunnerConfig): The configuration for the MoE runner.
    - b1 (Optional[torch.Tensor]): Optional bias for w1.
    - b2 (Optional[torch.Tensor]): Optional bias for w2.
    - use_fp8_w8a8 (bool): If True, use fp8 arithmetic to compute the inner
        products for w1 and w2. Defaults to False.
    - use_int8_w8a8 (bool): If True, use int8 arithmetic to compute the inner
        products for w1 and w2. Defaults to False.
    - use_int8_w8a16 (bool): If True, use fp8 arithmetic to compute the inner
        products for w1 and w2. Defaults to False.
    - use_int4_w4a16 (bool): If True, use matmul of int4 weight and bf16/fp16
        activation to compute the inner products for w1 and w2.
        Defaults to False.
    - w1_scale (Optional[torch.Tensor]): Optional scale to be used for
        w1.
    - w2_scale (Optional[torch.Tensor]): Optional scale to be used for
        w2.
    - a1_scale (Optional[torch.Tensor]): Optional scale to be used for
        a1.
    - a2_scale (Optional[torch.Tensor]): Optional scale to be used for
        a2.
    - block_shape: (Optional[List[int]]): Optional block size for block-wise
        quantization.
    - gemm1_alpha (Optional[float]): Optional gemm1_alpha for the activation
        function.
    - gemm1_limit (Optional[float]): Optional gemm1_limit for the swiglu activation
        function.

    Returns:
    - torch.Tensor: The output tensor after applying the MoE layer.
    """
    if _is_xpu and not get_moe_runner_backend().is_triton():
        topk_weight, topk_ids, _ = topk_output
        topk_weight, topk_ids = route_dropped_experts_to_local(
            topk_weights=topk_weight,
            topk_ids=topk_ids,
            moe_runner_config=moe_runner_config,
        )
        from sgl_kernel import fused_experts as sgl_fused_experts

        return sgl_fused_experts(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            b1=b1,
            b2=b2,
            use_fp8_w8a8=use_fp8_w8a8,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_zp=w1_zp,
            w2_zp=w2_zp,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            block_shape=block_shape,
            # These were previously dropped, which silently computed a plain
            # silu*up for GPT-OSS-style experts instead of the clamped
            # gate*sigmoid(gate*alpha)*(up+1) the config asks for.
            activation=(
                "gelu"
                if moe_runner_config.activation == "gelu_tanh"
                else moe_runner_config.activation
            ),
            routed_scaling_factor=moe_runner_config.routed_scaling_factor,
            gemm1_alpha=moe_runner_config.gemm1_alpha,
            gemm1_limit=moe_runner_config.gemm1_clamp_limit,
            swiglu_limit=moe_runner_config.swiglu_limit,
        )

    return fused_experts(
        hidden_states,
        w1,
        w2,
        topk_output,
        moe_runner_config=moe_runner_config,
        b1=b1,
        b2=b2,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        per_channel_quant=per_channel_quant,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_zp=w1_zp,
        w2_zp=w2_zp,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        block_shape=block_shape,
        scale_ue8m0=scale_ue8m0,
    )
