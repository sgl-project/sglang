from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.layers.moe.moe_runner.base import (
    DispatchMoeRunnerCore,
    MoeQuantInfo,
    MoeRunnerConfig,
)
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
    route_dropped_experts_to_local,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.base import (
        CombineInput,
        DispatchOutput,
    )


@dataclass
class IntelXpuMoeQuantInfo(MoeQuantInfo):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    b13: Optional[torch.Tensor] = None
    b2: Optional[torch.Tensor] = None
    w13_scale: Optional[torch.Tensor] = None
    w2_scale: Optional[torch.Tensor] = None
    block_shape: Optional[list[int]] = None
    use_fp8_w8a8: bool = False
    use_mxfp4_w4a16: bool = False


def can_use_xpu_fp8_moe(
    config: MoeRunnerConfig,
    weight_block_size: Optional[list[int]],
    *,
    use_mxfp8: bool = False,
) -> bool:
    """Check FP8 layouts and runner options supported by native XPU MoE."""
    valid_block = (
        weight_block_size in (None, [1, 32])
        if use_mxfp8
        else weight_block_size in (None, [128, 128])
    )
    supported_act = (config.activation, config.is_gated) in (
        ("silu", True),
        ("gelu_tanh", True),
        ("relu2", False),
    )
    is_ep = (
        config.num_experts is not None
        and config.num_local_experts is not None
        and config.num_experts != config.num_local_experts
    )
    return (
        config.params_dtype == torch.bfloat16
        and valid_block
        and supported_act
        and not config.apply_router_weight_on_input
        and not config.no_combine
        and not is_ep
    )


class IntelXpuRunnerCore(DispatchMoeRunnerCore):
    """MoE runner core backed by ``sgl_kernel.fused_experts`` on Intel XPU."""

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.INTEL_XPU

    def run_from_dispatch(
        self,
        dispatch_output: DispatchOutput,
        quant_info: IntelXpuMoeQuantInfo,
        runner_config: MoeRunnerConfig,
        hooks: Any = None,
    ) -> CombineInput:
        from sgl_kernel import fused_experts

        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

        topk_weights, topk_ids, _ = dispatch_output.topk_output
        topk_weights, topk_ids = route_dropped_experts_to_local(
            topk_weights=topk_weights, topk_ids=topk_ids
        )
        # sgl-kernel-xpu's "gelu" implements the tanh approximation.
        activation = (
            "gelu"
            if quant_info.use_fp8_w8a8 and runner_config.activation == "gelu_tanh"
            else runner_config.activation
        )
        output = fused_experts(
            dispatch_output.hidden_states,
            quant_info.w13_weight,
            quant_info.w2_weight,
            topk_weights,
            topk_ids,
            b1=quant_info.b13,
            b2=quant_info.b2,
            use_mxfp4_w4a16=quant_info.use_mxfp4_w4a16,
            use_fp8_w8a8=quant_info.use_fp8_w8a8,
            w1_scale=quant_info.w13_scale,
            w2_scale=quant_info.w2_scale,
            block_shape=quant_info.block_shape,
            activation=activation,
            routed_scaling_factor=runner_config.routed_scaling_factor,
            gemm1_alpha=runner_config.gemm1_alpha,
            gemm1_limit=runner_config.gemm1_clamp_limit,
            swiglu_limit=runner_config.swiglu_limit,
        )
        return StandardCombineInput(hidden_states=output)
