# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import logging
from collections.abc import Callable
from typing import Optional

import torch

from sglang.srt.layers.parameter import (
    GroupQuantScaleParameter,
    ModelWeightParameter,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_scheme import (
    CompressedTensorsLinearScheme,
)
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_mxfp4_layer_for_marlin,
)
from sglang.srt.layers.utils.common import copy_or_rebind_param

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsW4A16Mxfp4", "XPUCompressedTensorsW4A4Mxfp4"]

MXFP4_GROUP_SIZE = 32


class _Mxfp4MarlinQuantConfig:
    """Carries the one field `prepare_mxfp4_layer_for_marlin` reads off
    `layer.quant_config`. Setting it is what enables that helper's group_size
    validation, which is skipped entirely when the attribute is absent."""

    group_size = MXFP4_GROUP_SIZE


class _CompressedTensorsMxfp4Linear(CompressedTensorsLinearScheme):
    group_size = MXFP4_GROUP_SIZE

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        if input_size_per_partition % self.group_size != 0:
            raise ValueError(
                f"MXFP4 requires the partitioned input size to be divisible by "
                f"{self.group_size}, got {input_size_per_partition}."
            )
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.params_dtype = params_dtype

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_packed", weight)

        # MXFP4 scales are raw E8M0 exponent bytes, not a float8 type.
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.group_size,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)


class CompressedTensorsW4A16Mxfp4(_CompressedTensorsMxfp4Linear):
    """Serve packed MXFP4 weights with BF16 activations via FP4 Marlin."""

    def __init__(self, has_input_activations: bool = False):
        self.has_input_activations = has_input_activations

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        layer.quant_config = _Mxfp4MarlinQuantConfig()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # prepare_mxfp4_layer_for_marlin operates on `weight`; compressed-tensors
        # names the packed weight `weight_packed`.
        copy_or_rebind_param(layer, "weight", layer.weight_packed.data)
        del layer.weight_packed

        prepare_mxfp4_layer_for_marlin(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return apply_fp4_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_global_scale=None,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )


class XPUCompressedTensorsW4A4Mxfp4(_CompressedTensorsMxfp4Linear):
    """Use the checkpoint's packed weights with dynamic MXFP4 on Xe3P."""

    @classmethod
    def get_min_capability(cls) -> int:
        return 35

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not hasattr(
            torch.ops.sgl_kernel, "sgl_per_token_group_quant_fp4"
        ) or not hasattr(torch.nn.functional, "scaled_mm"):
            raise RuntimeError(
                "Intel XPU MXFP4 W4A4 linear requires the XPU FP4 activation "
                "quantizer and PyTorch's block-scaled scaled_mm."
            )
        logger.info_once("Using Intel XPU scaled_mm for native MXFP4 W4A4 linear")

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sgl_kernel import sgl_per_token_group_quant_fp4

        hidden_size = x.shape[-1]
        output_shape = (*x.shape[:-1], layer.output_size_per_partition)
        if x.numel() == 0:
            return x.new_empty(output_shape)
        packed, scales = sgl_per_token_group_quant_fp4(
            x.reshape(-1, hidden_size).contiguous(), group_size=self.group_size
        )
        scaling = torch.nn.functional.ScalingType.BlockWise1x32
        output = torch.nn.functional.scaled_mm(
            packed.view(torch.float4_e2m1fn_x2),
            layer.weight_packed.view(torch.float4_e2m1fn_x2).t(),
            scales.view(torch.float8_e8m0fnu),
            scaling,
            layer.weight_scale.view(torch.float8_e8m0fnu),
            scaling,
            bias=bias,
            output_dtype=x.dtype,
        )
        return output.reshape(output_shape)
