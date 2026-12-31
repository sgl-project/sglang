from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from torch.nn import Module, Parameter

from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_a2a_backend
from sglang.srt.utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.layers.moe.utils import RoutingMethodType

logger = logging.getLogger(__name__)


class Mxfp4HummingMoEMethod:
    """MXFP4 (E8M0 scales) MoE quantization method using the Humming runner.

    Used for DeepSeek-V4 FP8 checkpoints when `--moe-runner-backend humming` is
    selected together with `SGLANG_DSV4_FP4_EXPERTS=1` (which sets
    ``Fp8Config.is_fp4_experts``). The FP8 base method handles raw weight
    creation; after load we register ``w{13,2}_weight_scale`` in
    ``float8_e8m0fnu`` and call ``prepare_humming_moe_layer`` to lay out the
    experts in the format the Humming kernel expects. Since MXFP4 scales use
    E8M0, create them directly in that dtype for Humming. MegaMoE keeps FP32
    scales because its current DeepGEMM layout transform expects FP32.
    """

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
        fp4_scale_dtype = (
            torch.float32
            if get_moe_a2a_backend().is_megamoe()
            else torch.float8_e8m0fnu
        )
        self._fp8.create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            fp4_scale_dtype=fp4_scale_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        from sglang.srt.layers.quantization.humming_utils import (
            humming_input_schema,
            prepare_humming_moe_layer,
        )
        from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
            _pad_intermediate_size,
        )

        # FP8 base normalization (ROCm-specific handling etc.)
        self._fp8.process_weights_after_loading(layer)

        if getattr(layer, "_mega_moe_weights_built", False):
            return

        input_schema = humming_input_schema(layer)
        if input_schema.get_activation_bits() < 16:
            # W2 activation groups must span the same padded K as the packed weights.
            _pad_intermediate_size(layer, warn=False)

        log_info_on_rank0(
            logger,
            f"Preparing DeepSeekV4 MXFP4 experts for Humming backend "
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
