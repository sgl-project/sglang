# SPDX-License-Identifier: Apache-2.0
"""W4AFP8 linear scheme: pack-quantized INT4 weights + dynamic FP8 activations.

SGLang's AOT ``sgl_kernel`` does not ship a dense CUTLASS W4A8 linear GEMM
(and upstream CUTLASS W4A8 linear is Hopper SM90-only, unavailable on
Blackwell SM100/SM103/SM120). Because compressed-tensors W4AFP8 linear layers
serialize identical ``pack_to_int32`` symmetric INT4 weights
(``weight_packed``, ``weight_scale``, ``weight_shape``) with dynamic
activations (no static ``input_scale``), this scheme serves them weight-only
via SGLang's GPTQ Marlin ``uint4b8`` kernel across SM80/SM90/SM100+.
"""

from __future__ import annotations

import logging
from typing import Callable

import torch

from sglang.srt.layers.parameter import (
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (
    CompressedTensorsWNA16,
)
from sglang.srt.layers.quantization.marlin_utils import MARLIN_SUPPORTED_GROUP_SIZES

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsW4AFP8"]


class CompressedTensorsW4AFP8(CompressedTensorsWNA16):
    """Serve compressed-tensors W4AFP8 packed INT4 linears via GPTQ Marlin."""

    def __init__(self, weight_quant, input_quant):
        if weight_quant.num_bits != 4 or not weight_quant.symmetric:
            raise ValueError(
                "CompressedTensorsW4AFP8 requires symmetric 4-bit INT weights, "
                f"got num_bits={weight_quant.num_bits}, "
                f"symmetric={weight_quant.symmetric}."
            )
        group_size = -1 if weight_quant.group_size is None else weight_quant.group_size
        if group_size not in MARLIN_SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"CompressedTensorsW4AFP8 requires group_size in "
                f"{MARLIN_SUPPORTED_GROUP_SIZES}, got {weight_quant.group_size}."
            )
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        super().__init__(
            strategy=weight_quant.strategy,
            num_bits=weight_quant.num_bits,
            group_size=weight_quant.group_size,
            symmetric=True,
            actorder=weight_quant.actorder,
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_size: int,
        input_size: int,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        super().create_weights(
            layer=layer,
            output_size=output_size,
            input_size=input_size,
            output_partition_sizes=output_partition_sizes,
            input_size_per_partition=input_size_per_partition,
            params_dtype=params_dtype,
            weight_loader=weight_loader,
            **kwargs,
        )
        layer.params_dtype = params_dtype
        # Checkpoints may store W4A8 weight_scale in either BF16 or FP32;
        # holding FP32 during load lets copy_with_check accept both without
        # downcast errors before process_weights_after_loading casts to act_type.
        old_scale = layer.weight_scale
        if isinstance(old_scale, GroupQuantScaleParameter):
            scale_param = GroupQuantScaleParameter(
                output_dim=0,
                input_dim=1,
                weight_loader=weight_loader,
                data=torch.empty_like(old_scale.data, dtype=torch.float32),
            )
        else:
            scale_param = ChannelQuantScaleParameter(
                output_dim=0,
                weight_loader=weight_loader,
                data=torch.empty_like(old_scale.data, dtype=torch.float32),
            )
        layer.register_parameter("weight_scale", scale_param)

    def dequantize_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        out_dtype = getattr(layer, "params_dtype", torch.bfloat16)
        return super().dequantize_weight(layer).to(out_dtype)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        logger.info_once(
            "Serving compressed-tensors W4AFP8 linear layers via GPTQ Marlin "
            "(weight-only INT4 with BF16/FP16 activations)."
        )
        act_dtype = self.kernel_config.act_type
        if layer.weight_scale.data.dtype != act_dtype:
            layer.weight_scale.data = layer.weight_scale.data.to(act_dtype)
        super().process_weights_after_loading(layer)
