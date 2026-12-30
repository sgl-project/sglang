# SPDX-License-Identifier: Apache-2.0

# Portable dynamic-token W8A8 INT8 MoE scheme (Triton / DeepGEMM) for SAIL/CUDA,
# the counterpart to the NPU-specific NPUCompressedTensorsW8A8Int8DynamicMoE.
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.sail.quantization.int8_moe_runner import (
    select_int8_moe_runner_backend,
)
from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.quantization.compressed_tensors.schemes.w8a8_int8_moe_common import (
    DynamicTokenInt8MoEScheme,
)
from sglang.srt.utils import is_gfx115_supported, is_hip

_is_gfx115_hip = is_hip() and is_gfx115_supported()
if _is_gfx115_hip:
    from sglang.kernels.ops.moe.w8a8_int8_gfx115x import w8a8_int8_gfx115x_decode

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

__all__ = ["CompressedTensorsW8A8Int8MoE"]

logger = logging.getLogger(__name__)


class CompressedTensorsW8A8Int8MoE(DynamicTokenInt8MoEScheme):
    """W8A8 INT8 dynamic-per-token fused MoE scheme for CUDA / SAIL.

    Only ``NPUCompressedTensorsW8A8Int8DynamicMoE`` exists for the
    compressed-tensors dynamic-token W8A8 MoE branch, so the branch raised
    ``NotImplementedError`` everywhere else. This scheme keeps the identical
    weight layout (per-expert INT8 weights + per-channel FP32 weight scales,
    dynamic per-token activation) but drives the portable Triton / DeepGEMM MoE
    runner through the same ``select_int8_moe_runner_backend`` helper that
    ``W8A8Int8MoEMethod`` uses.
    """

    def __init__(self, weight_quant, input_quant):
        self.weight_quant = weight_quant
        self.input_quant = input_quant

        self._validate_quantization()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.w13_weight = torch.nn.Parameter(
            layer.w13_weight.data, requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(layer.w2_weight.data, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(
            layer.w13_weight_scale.data, requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            layer.w2_weight_scale.data, requires_grad=False
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(select_int8_moe_runner_backend(), moe_runner_config)

    def _gfx115_decode_args(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import (
            StandardTopKOutput,
            StandardTopKOutputPacked,
        )

        if not isinstance(dispatch_output, StandardDispatchOutput):
            return None
        topk_output = dispatch_output.topk_output
        if not isinstance(topk_output, (StandardTopKOutput, StandardTopKOutputPacked)):
            return None
        hidden = dispatch_output.hidden_states
        if (
            hidden is None
            or hidden.dim() != 2
            or hidden.dtype not in (torch.bfloat16, torch.float16)
        ):
            return None
        tokens = hidden.shape[0]
        if tokens == 0 or tokens > 8:
            return None
        cfg = self.moe_runner_config
        if (
            cfg.activation != "silu"
            or not cfg.is_gated
            or cfg.apply_router_weight_on_input
            or cfg.no_combine
            or cfg.num_fused_shared_experts not in (None, 0)
            or cfg.num_experts != cfg.num_local_experts
        ):
            return None
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        if (
            w13.dtype != torch.int8
            or w2.dtype != torch.int8
            or w13.dim() != 3
            or w2.dim() != 3
        ):
            return None
        experts, n13, k = w13.shape
        experts2, hidden_size, inter = w2.shape
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
        if (
            experts2 != experts
            or n13 != 2 * inter
            or hidden_size != k
            or topk_ids.dim() != 2
            or topk_ids.shape[0] != tokens
            or topk_ids.shape[1] != cfg.top_k
        ):
            return None
        scale = cfg.routed_scaling_factor
        if scale is None:
            scale = 1.0
        return (
            hidden,
            w13,
            w2,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_ids,
            topk_weights,
            float(scale),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if _is_gfx115_hip:
            args = self._gfx115_decode_args(layer, dispatch_output)
            if args is not None:
                from sglang.srt.layers.moe.token_dispatcher.standard import (
                    StandardCombineInput,
                )

                return StandardCombineInput(
                    hidden_states=w8a8_int8_gfx115x_decode(*args)
                )
        if self.runner.runner_backend.is_deep_gemm():
            from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

            quant_info = DeepGemmMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                use_int8=True,
                per_channel_quant=True,
                w13_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                block_shape=None,
            )
        else:
            quant_info = TritonMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                use_int8_w8a8=True,
                per_channel_quant=True,
                w13_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                a13_scale=layer.w13_input_scale,
                a2_scale=layer.w2_input_scale,
            )
        return self.runner.run(dispatch_output, quant_info)
