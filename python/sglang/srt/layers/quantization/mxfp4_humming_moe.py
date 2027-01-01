from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from torch.nn import Module, Parameter

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.utils import log_info_on_rank0, round_up

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.layers.moe.utils import RoutingMethodType

logger = logging.getLogger(__name__)


class Mxfp4HummingMoEMethod:
    """Humming runner for FP8 checkpoints with MXFP4 routed experts."""

    def __init__(self, fp8_method, prefix: str):
        self._fp8 = fp8_method
        self.prefix = prefix

    def create_moe_runner(self, layer, moe_runner_config):
        from sglang.srt.layers.moe.moe_runner import MoeRunner

        self.runner = MoeRunner(MoeRunnerBackend.HUMMING, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        return self.runner.runner_backend

    def get_moe_routing_method_type(
        self, layer: Module, requested_method: RoutingMethodType | None
    ) -> RoutingMethodType | None:
        return requested_method

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if hidden_size % 128 or intermediate_size_per_partition % 32:
            raise ValueError(
                f"MXFP4 Humming requires hidden_size ({hidden_size}) divisible by 128 "
                f"and intermediate_size_per_partition ({intermediate_size_per_partition}) "
                "divisible by 32."
            )
        # FusedMoE slices by checkpoint width and zero-fills each gate, up and down
        # tail. Keep Humming's W13 (N multiple of 256) and W2 (K multiple of 128) in sync.
        padded_size = round_up(intermediate_size_per_partition, 128)
        layer.intermediate_size_per_partition = padded_size
        layer.moe_runner_config.intermediate_size_per_partition = padded_size
        self._fp8.create_weights(
            layer,
            num_experts,
            hidden_size,
            padded_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        from sglang.srt.layers.quantization.humming_utils import (
            humming_input_schema,
            prepare_humming_moe_layer,
        )

        # FP8 base normalization (ROCm-specific handling etc.)
        self._fp8.process_weights_after_loading(layer)

        if getattr(layer, "_mega_moe_weights_built", False):
            return

        input_schema = humming_input_schema(layer)
        log_info_on_rank0(
            logger,
            f"Preparing MXFP4 experts for Humming backend "
            f"(layer: {self.prefix}, intermediate: {layer.intermediate_size_per_partition}, "
            f"activation bits: {input_schema.get_activation_bits()}, "
            f"group size: {input_schema.input_scale_group_size})...",
        )

        layer.register_parameter(
            "w13_weight_scale",
            Parameter(
                layer.w13_weight_scale_inv.to(torch.float8_e8m0fnu),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "w2_weight_scale",
            Parameter(
                layer.w2_weight_scale_inv.to(torch.float8_e8m0fnu),
                requires_grad=False,
            ),
        )
        del layer.w13_weight_scale_inv
        del layer.w2_weight_scale_inv

        prepare_humming_moe_layer(layer, {"quant_method": "mxfp4"})
        layer._dsv4_mxfp4_backend = "humming"

    def apply(
        self,
        layer: Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.humming import HummingMoeQuantInfo

        quant_info = HummingMoeQuantInfo(layer=layer)
        return self.runner.run(dispatch_output, quant_info)
