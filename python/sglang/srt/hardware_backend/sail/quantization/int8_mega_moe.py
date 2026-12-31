"""SAIL SM80 INT8 MegaMoE method with shared checkpoint parameter creation."""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.sail.moe.mega_moe_sm80 import (
    SM80_INT8_MMA_TYPE,
    ExpertCheckpointValidator,
    process_weights_after_loading,
    restore_weights_before_loading,
)
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8MoEMethod
from sglang.srt.runtime_context import get_spec, process_model_config


class SailInt8MegaMoEMethod(W8A8Int8MoEMethod):
    use_sail_mega_moe = True

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        if layer.moe_tp_size != 1:
            raise ValueError(
                "PPU SM80 INT8 MegaMoE requires MoE tensor parallel size 1."
            )
        if layer.num_fused_shared_experts:
            raise ValueError("PPU SM80 INT8 MegaMoE requires separate shared experts.")
        intermediate = intermediate_size_per_partition
        if (
            hidden_size < 2048
            or hidden_size % 512
            or intermediate <= 0
            or intermediate % 256
        ):
            raise ValueError(
                "PPU SM80 INT8 MegaMoE needs hidden_size >= 2048 divisible by "
                "512 and a positive moe_intermediate_size divisible by 256."
            )
        layer._mega_moe_mma_type = SM80_INT8_MMA_TYPE
        # NextN shares the target's logical experts. GLM may allocate unused
        # replicas, while V4 omits them. DSpark has its own stage-local count.
        logical_count = None
        if layer.is_draft and get_spec().speculative_algorithm != "DSPARK":
            logical_count = process_model_config().hf_text_config.n_routed_experts
        extra_weight_attrs["weight_loader"] = ExpertCheckpointValidator(
            layer,
            extra_weight_attrs["weight_loader"],
            hidden_size,
            intermediate,
            logical_count,
        )
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate,
            params_dtype,
            **extra_weight_attrs,
        )

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        restore_weights_before_loading(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        process_weights_after_loading(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = None

    def apply(self, layer, dispatch_output):
        raise RuntimeError("Prepared INT8 MegaMoE weights require the MegaMoE path")
