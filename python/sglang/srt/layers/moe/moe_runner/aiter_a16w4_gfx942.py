"""MXFP4 routed experts on gfx942 (MI300X / MI325X) through AITER's A16W4 MoE.

gfx942 has no FP4 MFMA, so AITER's MXFP4 fused MoE does not run there, and FP4
experts (DeepSeek-V4) had to be dequantized to block FP8 at load time
(SGLANG_DSV4_FP4_DEQUANT=1), which doubles their memory. AITER's
``flydsl_a16w4_moe`` keeps the experts in MXFP4 and decodes them inside the FlyDSL
kernel (bf16 activations, K=16 MFMA on gfx942), for the clamped SwiGLU these
models use.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers import zero_copy_context
from sglang.srt.utils import is_gfx942_supported, is_hip

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.aiter import (
        AiterMoeQuantInfo,
        AiterRunnerInput,
    )
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

logger = logging.getLogger(__name__)

_is_gfx942 = is_hip() and is_gfx942_supported()


@functools.cache
def _has_a16w4_moe_kernel() -> bool:
    try:
        from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (  # noqa: F401
            flydsl_a16w4_moe,
        )
    except ImportError:
        logger.warning(
            "The installed AITER has no flydsl_a16w4_moe; MXFP4 experts on gfx942 "
            "keep the default AITER MoE path (set SGLANG_DSV4_FP4_DEQUANT=1 to "
            "dequantize them to FP8 instead)."
        )
        return False
    return True


def use_gfx942_a16w4_moe(
    *, moe_ep_size: int, moe_runner_config: MoeRunnerConfig
) -> bool:
    """Whether a layer's MXFP4 experts run through the A16W4 kernel: gfx942, an AITER
    that has it, every expert local (the kernel takes no expert mask), and a gated
    SiLU with a clamp limit, no router weight on the input and combined output."""
    return (
        _is_gfx942
        and moe_ep_size == 1
        and moe_runner_config.activation == "silu"
        and moe_runner_config.is_gated
        and (moe_runner_config.swiglu_limit or 0.0) > 0
        and not moe_runner_config.apply_router_weight_on_input
        and not moe_runner_config.no_combine
        and _has_a16w4_moe_kernel()
    )


def shuffle_experts_for_a16w4(layer: torch.nn.Module) -> None:
    """Pre-shuffle the packed MXFP4 expert weights and their E8M0 scales into AITER's
    standard separated A16W4 layout (gate and up stay in two halves of w13)."""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    num_experts = layer.w13_weight.shape[0]
    for scale in (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv):
        scale.data = shuffle_scale_a16w4(
            scale.data.reshape(-1, scale.shape[-1]).contiguous(), num_experts, False
        )
    for weight in (layer.w13_weight, layer.w2_weight):
        weight.data = shuffle_weight_a16w4(weight.data.contiguous(), 16, False)
        weight.is_shuffled = True


def run_a16w4_moe(
    *, runner_input: AiterRunnerInput, quant_info: AiterMoeQuantInfo
) -> torch.Tensor:
    """Routed experts for this rank's tokens (sorting, both GEMMs and the top-k
    combine); the caller keeps the TP all-reduce."""
    from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import flydsl_a16w4_moe

    hidden_states = runner_input.hidden_states
    w13 = quant_info.w13_weight.view(torch.uint8)
    w2 = quant_info.w2_weight.view(torch.uint8)
    return flydsl_a16w4_moe(
        hidden_states=hidden_states.contiguous(),
        w1=w13,
        w2=w2,
        w1_scale=quant_info.w13_scale.view(torch.uint8),
        w2_scale=quant_info.w2_scale.view(torch.uint8),
        topk_ids=runner_input.topk_ids.to(torch.int32).contiguous(),
        topk_weights=runner_input.topk_weights.to(torch.float32).contiguous(),
        swiglu_limit=quant_info.swiglu_limit,
        logical_inter_dim=w13.shape[1] // 2 - quant_info.intermediate_pad,
        activation_bf16=True,
        out=zero_copy_context.get_moe_output_spec(
            torch.Size((hidden_states.shape[0], w2.shape[1])),
            hidden_states.dtype,
            hidden_states.device,
        ),
    )
