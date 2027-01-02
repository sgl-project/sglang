# SPDX-License-Identifier: Apache-2.0
"""fractional_q4 dense linear on Intel XPU via torch's int4pack GEMM."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.hardware_backend.xpu.quantization.int4pack_utils import (
    SUPPORTED_GROUP_SIZES,
    xpu_int4pack_mm,
)
from sglang.srt.layers.quantization.fractional_q4 import FractionalQ4Weight
from sglang.srt.layers.quantization.utils import replace_parameter

__all__ = ["FractionalQ4XPULinearKernel"]

# innerKTiles argument of _convert_weight_to_int4pack used by the XPU int4 GEMM.
_INNER_K_TILES = 8


class FractionalQ4XPULinearKernel:
    """W4A16 against the integer-zero-point part, plus the fractional residual.

    Supports ``bfloat16`` activations only: scales are packed as ``bfloat16`` to
    match the XPU int4pack op, and the residual GEMM runs directly in
    ``bfloat16`` (same error as an fp32 round trip while saving two casts per
    linear).
    """

    def __init__(self, group_size: int):
        if group_size not in SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"fractional_q4 on XPU requires group_size in "
                f"{SUPPORTED_GROUP_SIZES}, got {group_size}."
            )
        self.group_size = group_size

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.fractional_q4_dtype != torch.bfloat16:
            raise ValueError(
                "fractional_q4 on XPU supports bfloat16 activations only, "
                f"got {layer.fractional_q4_dtype}."
            )
        weight = FractionalQ4Weight.from_packed(
            layer.weight_packed.data,
            layer.weight_scale.data,
            layer.weight_offset.data,
        )
        # The checkpoint already uses the int4pack byte layout (low nibble = even k).
        qweight = torch.ops.aten._convert_weight_to_int4pack(
            layer.weight_packed.data.contiguous(), _INNER_K_TILES
        )
        replace_parameter(layer, "weight_packed", qweight)
        replace_parameter(
            layer, "weight_scale", weight.scale.t().contiguous().to(torch.bfloat16)
        )
        del layer.weight_offset
        layer.register_parameter(
            "weight_zero_point",
            torch.nn.Parameter(weight.zero.t().contiguous(), requires_grad=False),
        )
        layer.register_parameter(
            "residual_scale_t",
            torch.nn.Parameter(
                weight.residual_scale.t().contiguous().to(layer.fractional_q4_dtype),
                requires_grad=False,
            ),
        )
        layer.xpu_out_features = weight.codes.shape[0]

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            raise ValueError(
                "fractional_q4 on XPU supports bfloat16 activations only, "
                f"got {x.dtype}."
            )
        out = xpu_int4pack_mm(
            x=x,
            qweight_packed=layer.weight_packed,
            group_size=self.group_size,
            scales=layer.weight_scale,
            zero_points=layer.weight_zero_point,
            out_features=layer.xpu_out_features,
            bias=bias,
        )
        m, k = x.shape
        group_sums = x.reshape(m, k // self.group_size, self.group_size).sum(dim=-1)
        return torch.addmm(out, group_sums, layer.residual_scale_t)
