"""Packed MXFP4 Mistral 5 experts served by Triton kernels (gfx1151/ROCm).

Keeps the routed experts packed (e2m1 nibbles + UE8M0 block-32 scales) instead
of dequantizing the full 90B-parameter stack to BF16 at load.
"""

from __future__ import annotations

import torch
from torch.nn import Module, Parameter

from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
)
from sglang.srt.layers.utils.common import set_weight_attrs

_MX_BLOCK = 32
_UE8M0_ONE = 127


class Mistral5Mxfp4TritonMoEMethod(FusedMoEMethodBase):
    def __init__(self, prefix: str):
        self.prefix = prefix
        self.runner = None
        self.moe_runner_config = None
        self.clamp_limit = 16.0

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if hidden_size % _MX_BLOCK or intermediate_size_per_partition % _MX_BLOCK:
            raise ValueError(
                f"MXFP4 experts need hidden ({hidden_size}) and per-rank "
                f"intermediate ({intermediate_size_per_partition}) sizes that are "
                f"multiples of {_MX_BLOCK}."
            )
        self.hidden_size = hidden_size
        self.hidden_pad = 0
        self.intermediate_size_per_partition = intermediate_size_per_partition
        self.num_experts = num_experts
        extra_weight_attrs.pop("with_bias", None)
        shapes = {
            "w13": (num_experts, intermediate_size_per_partition, hidden_size),
            "w2": (num_experts, hidden_size, intermediate_size_per_partition),
        }
        for name, (experts, rows, cols) in shapes.items():
            weight = Parameter(
                torch.zeros(experts, rows, cols // 2, dtype=torch.uint8),
                requires_grad=False,
            )
            layer.register_parameter(f"{name}_weight", weight)
            set_weight_attrs(weight, extra_weight_attrs)
            scale = Parameter(
                torch.full(
                    (experts, rows, cols // _MX_BLOCK), _UE8M0_ONE, dtype=torch.uint8
                ),
                requires_grad=False,
            )
            layer.register_parameter(f"{name}_weight_scale", scale)
            set_weight_attrs(scale, extra_weight_attrs)
            scale.quant_method = "group"

    def process_weights_after_loading(
        self, layer: Module, *, dummy_weights: bool = False
    ) -> None:
        return

    def create_moe_runner(self, layer: Module, moe_runner_config) -> None:
        self.moe_runner_config = moe_runner_config
        self.runner = None
        if moe_runner_config.is_gated or moe_runner_config.activation != "relu2":
            raise NotImplementedError(
                "The MXFP4 Triton expert path implements non-gated relu2 only."
            )
        if moe_runner_config.apply_router_weight_on_input:
            raise NotImplementedError(
                "The MXFP4 Triton expert path applies router weights after the experts."
            )
        if moe_runner_config.gemm1_clamp_limit is not None:
            self.clamp_limit = float(moe_runner_config.gemm1_clamp_limit)

    def get_moe_runner_backend(self, layer: Module):
        # None: apply() consumes standard TopK with local expert ids.
        return None

    def get_moe_routing_method_type(self, layer: Module, requested_method):
        return requested_method

    @torch.no_grad()
    def apply(self, layer: Module, dispatch_output):
        from sglang.kernels.ops.moe.mxfp4_latent_moe import mxfp4_latent_moe
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        topk_output = dispatch_output.topk_output
        if not TopKOutputChecker.format_is_standard(topk_output):
            raise NotImplementedError("MXFP4 Triton experts require standard TopK.")
        topk_weights, topk_ids, _ = topk_output
        out = mxfp4_latent_moe(
            dispatch_output.hidden_states,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
            topk_weights,
            topk_ids,
            clamp_limit=self.clamp_limit,
        )
        return StandardCombineInput(hidden_states=out)

    def get_triton_quant_info(self, layer: Module):
        raise NotImplementedError(
            "MXFP4 Triton experts are not supported through the LoRA MoE runner."
        )
