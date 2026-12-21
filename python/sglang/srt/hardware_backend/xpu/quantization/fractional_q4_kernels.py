# SPDX-License-Identifier: Apache-2.0
"""fractional_q4 dense linear on Intel XPU via torch's int4pack GEMM."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.hardware_backend.xpu.quantization.int4pack_utils import (
    SUPPORTED_GROUP_SIZES,
)
from sglang.srt.layers.quantization.fractional_q4 import FractionalQ4Weight
from sglang.srt.layers.quantization.utils import replace_parameter

__all__ = ["FractionalQ4XPULinearKernel"]

# innerKTiles argument of _convert_weight_to_int4pack used by the XPU int4 GEMM.
_INNER_K_TILES = 8


class FractionalQ4XPULinearKernel:
    """W4A16 against the integer-zero-point part, plus the fractional residual.

    The XPU op reads its scales as bf16 whatever their dtype, so the fp16
    checkpoint scales are rounded to bf16 here. The residual GEMM runs in the
    activation dtype: its error is the same as an fp32 round trip (the output
    is rounded to that dtype either way) and it saves two casts per linear.
    """

    def __init__(self, group_size: int):
        if group_size not in SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"fractional_q4 on XPU requires group_size in "
                f"{SUPPORTED_GROUP_SIZES}, got {group_size}."
            )
        self.group_size = group_size

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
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

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = torch.ops.aten._weight_int4pack_mm_with_scales_and_zeros(
            x.contiguous(),
            layer.weight_packed,
            self.group_size,
            layer.weight_scale,
            layer.weight_zero_point,
        )
        m, k = x.shape
        group_sums = x.reshape(m, k // self.group_size, self.group_size).sum(dim=-1)
        out = torch.addmm(out, group_sums, layer.residual_scale_t)
        if bias is not None:
            out = out + bias
        return out
