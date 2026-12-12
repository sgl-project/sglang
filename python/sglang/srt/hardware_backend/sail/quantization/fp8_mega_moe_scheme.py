"""SAIL channelwise FP8 MegaMoE scheme with shared checkpoint parameter creation."""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.sail.quantization.fp8_mega_moe import (
    configure_weights,
    prepare_weights,
    restore_weights_before_loading,
    validate_quantization,
    validate_runner,
)
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8_moe import (
    CompressedTensorsW8A8Fp8MoE,
)


class SailFp8MegaMoEScheme(CompressedTensorsW8A8Fp8MoE):
    use_ppu_mega_moe = True

    def __init__(self, weight_quant, input_quant):
        validate_quantization(weight_quant, input_quant)
        super().__init__(weight_quant, input_quant)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        configure_weights(
            layer, hidden_size, intermediate_size_per_partition, extra_weight_attrs
        )
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        restore_weights_before_loading(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        prepare_weights(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        validate_runner(moe_runner_config)
        self.runner = None

    def apply_weights(self, layer, dispatch_output):
        raise RuntimeError(
            "PPU FP8 MegaMoE weights must run through the model's MegaMoE "
            "forward path; the ordinary MoE runner cannot consume this layout."
        )
