# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/layers/quantization/fp8.py

"""Register FP8 linear parameters before backend-specific weight processing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from sglang.srt.layers.parameter import (
    BlockQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from sglang.srt.utils.log_utils import print_warning_once

if TYPE_CHECKING:
    from sglang.srt.layers.linear import LinearBase


def validate_block_quant_shapes(
    layer: LinearBase,
    quant_config,
    input_size: int,
    input_size_per_partition: int,
    output_size: int,
    output_size_per_partition: int,
    output_partition_sizes: list[int],
    skip_block_quant_check: bool = False,
) -> None:
    block_n, block_k = (
        quant_config.weight_block_size[0],
        quant_config.weight_block_size[1],
    )

    if skip_block_quant_check:
        print_warning_once("Skipping block quantization checks for weight partition.")
    else:
        tp_group = layer.tp_group
        tp_size = tp_group.world_size if tp_group is not None else 1
        # Required by row parallel
        if tp_size > 1 and input_size // input_size_per_partition == tp_size:
            if input_size_per_partition % block_k != 0:
                raise ValueError(
                    f"Weight input_size_per_partition = "
                    f"{input_size_per_partition} is not divisible by "
                    f"weight quantization block_k = {block_k}."
                )
        # Required by column parallel or enabling merged weights
        if (tp_size > 1 and output_size // output_size_per_partition == tp_size) or len(
            output_partition_sizes
        ) > 1:
            for output_partition_size in output_partition_sizes:
                if output_partition_size % block_n != 0:
                    raise ValueError(
                        f"Weight output_partition_size = "
                        f"{output_partition_size} is not divisible by "
                        f"weight quantization block_n = {block_n}."
                    )


def register_fp8_linear_weights(
    layer: torch.nn.Module,
    *,
    block_quant: bool,
    quant_config,
    use_mxfp8: bool,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    input_size: int,
    output_size: int,
    params_dtype: torch.dtype,
    weight_loader: Callable | None,
    is_checkpoint_fp8_serialized: bool,
    skip_block_quant_check: bool = False,
) -> None:
    """Register this TP shard in checkpoint layout, preserving the caller's loader."""
    output_size_per_partition = sum(output_partition_sizes)
    layer.logical_widths = output_partition_sizes
    layer.input_size_per_partition = input_size_per_partition
    layer.output_size_per_partition = output_size_per_partition
    layer.orig_dtype = params_dtype

    if block_quant:
        block_n, block_k = quant_config.weight_block_size
        validate_block_quant_shapes(
            layer,
            quant_config,
            input_size,
            input_size_per_partition,
            output_size,
            output_size_per_partition,
            output_partition_sizes,
            skip_block_quant_check,
        )
    else:
        block_n, block_k = None, None

    # Create the weight
    weight_dtype = torch.float8_e4m3fn if is_checkpoint_fp8_serialized else params_dtype
    weight = ModelWeightParameter(
        data=torch.empty(
            output_size_per_partition, input_size_per_partition, dtype=weight_dtype
        ),
        input_dim=1,
        output_dim=0,
        weight_loader=weight_loader,
    )
    layer.register_parameter("weight", weight)

    if is_checkpoint_fp8_serialized:
        if block_quant:
            if hasattr(quant_config, "activation_scheme"):
                assert quant_config.activation_scheme == "dynamic"
            elif hasattr(quant_config, "linear_activation_scheme"):
                assert quant_config.linear_activation_scheme == "dynamic"

            scale_dtype = torch.uint8 if use_mxfp8 else torch.float32
            scale_init = torch.zeros if scale_dtype == torch.uint8 else torch.empty
            scale = BlockQuantScaleParameter(
                data=scale_init(
                    (output_size_per_partition + block_n - 1) // block_n,
                    (input_size_per_partition + block_k - 1) // block_k,
                    dtype=scale_dtype,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            scale.format_ue8m0 = use_mxfp8
            if scale_dtype != torch.uint8:
                scale[:] = torch.finfo(torch.float32).min
            layer.register_parameter("weight_scale_inv", scale)
        else:
            scale = PerTensorScaleParameter(
                data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                weight_loader=weight_loader,
            )
            scale[:] = torch.finfo(torch.float32).min
            layer.register_parameter("weight_scale", scale)

        # INPUT ACTIVATION SCALE
        if (
            hasattr(quant_config, "activation_scheme")
            and quant_config.activation_scheme == "static"
        ) or (
            hasattr(quant_config, "linear_activation_scheme")
            and quant_config.linear_activation_scheme == "static"
        ):
            scale = PerTensorScaleParameter(
                data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                weight_loader=weight_loader,
            )

            scale[:] = torch.finfo(torch.float32).min
            layer.register_parameter("input_scale", scale)
        else:
            layer.register_parameter("input_scale", None)
