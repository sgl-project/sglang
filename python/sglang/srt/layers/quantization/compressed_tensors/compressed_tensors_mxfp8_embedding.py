# SPDX-License-Identifier: Apache-2.0
"""compressed-tensors MXFP8 embedding support."""

from __future__ import annotations

from typing import Any, List, Optional

import torch
import torch.nn.functional as F
from compressed_tensors.config import CompressionFormat
from compressed_tensors.quantization import QuantizationStrategy, QuantizationType

from sglang.srt.layers.parameter import (
    GroupQuantScaleParameter,
    ModelWeightParameter,
)
from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_mxfp8 import (
    MXFP8_GROUP_SIZE,
    dequant_mxfp8_weight,
)

__all__ = [
    "CompressedTensorsMxfp8EmbeddingMethod",
    "is_mxfp8_embedding_weight",
]


def is_mxfp8_embedding_weight(weights: Any, quant_format: Optional[str]) -> bool:
    """Whether a compressed-tensors weight target describes an MXFP8 table."""
    return (
        weights is not None
        # FLOAT/GROUP/32 alone also describes ordinary grouped FP8, whose
        # scales are floating point; only this format stores UE8M0 bytes.
        and quant_format == CompressionFormat.mxfp8_quantized.value
        and weights.type == QuantizationType.FLOAT
        and weights.num_bits == 8
        and weights.strategy == QuantizationStrategy.GROUP
        and weights.group_size == MXFP8_GROUP_SIZE
        and weights.symmetric
        and not weights.dynamic
        and weights.scale_dtype in (None, torch.uint8)
    )


class CompressedTensorsMxfp8EmbeddingMethod(QuantizeMethodBase):
    """MXFP8 embedding: fp8 e4m3 weights with a uint8 (E8M0) scale per
    ``MXFP8_GROUP_SIZE`` columns, dequantized on gather."""

    def __init__(self, params_dtype: torch.dtype = torch.bfloat16) -> None:
        self.params_dtype = params_dtype

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        if input_size_per_partition % MXFP8_GROUP_SIZE != 0:
            raise ValueError(
                f"MXFP8 embedding dimension {input_size_per_partition} is not a "
                f"multiple of {MXFP8_GROUP_SIZE}"
            )
        self.params_dtype = params_dtype
        num_rows = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.empty(
                    num_rows,
                    input_size_per_partition,
                    dtype=torch.float8_e4m3fn,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )
        layer.register_parameter(
            "weight_scale",
            GroupQuantScaleParameter(
                data=torch.full(
                    (
                        num_rows,
                        input_size_per_partition // MXFP8_GROUP_SIZE,
                    ),
                    127,
                    dtype=torch.uint8,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "MXFP8 embedding is gather-only; use embedding() instead."
        )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        ids = input_.long()
        # uint8 views keep the gather independent of fp8 index_select support.
        values = F.embedding(ids, layer.weight.view(torch.uint8)).view(
            torch.float8_e4m3fn
        )
        scales = F.embedding(ids, layer.weight_scale)
        out_dtype = getattr(layer, "output_dtype", None) or self.params_dtype
        return dequant_mxfp8_weight(values, scales, out_dtype)
