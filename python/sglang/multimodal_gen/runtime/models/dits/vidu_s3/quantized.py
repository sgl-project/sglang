# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/modules/quantized.py).
"""Final inference weight formats. These layers never quantize or repack weights."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def prepare_int8_weights(model: nn.Module, device: torch.device) -> None:
    """Store every Int8Linear in the layout this GPU's kernel reads fastest.

    On SM103 the weights' INT8 values are held in BF16, which represents
    -127..127 exactly; the BF16 kernel returns the same bits as the INT8 kernel
    and costs one extra byte per weight. On SM12x the weight scales are stored
    group-major, with the same values and shape, and each single-GPU gated MLP
    fuses FC1, SwiGLU and FC2's activation quantization (``interleave_fc1``).
    """
    from sglang.kernels.ops.gemm.vidu_s3_int8 import (
        exact_bf16_supported,
        scales_by_group_supported,
    )

    bf16 = exact_bf16_supported(device)
    by_group = scales_by_group_supported(device)
    for module in model.modules():
        if not isinstance(module, Int8Linear):
            continue
        if bf16 and module.weight.dtype == torch.int8:
            module.weight = module.weight.to(torch.bfloat16)
        if by_group:
            module.weight_scale = module.weight_scale.T.contiguous().T
    if by_group:
        from .layers import GatedMLP

        for module in model.modules():
            if isinstance(module, GatedMLP) and isinstance(
                module.linear_fc1, Int8Linear
            ):
                module.interleave_fc1()


class Int8Linear(nn.Module):
    """Groupwise W8A8 with [out_features, in_features / group_size] FP32 scales.

    ``weight`` holds INT8 values, stored as INT8 or, after
    ``prepare_int8_weights``, as BF16.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 64,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if (
            in_features <= 0
            or out_features <= 0
            or group_size <= 0
            or in_features % group_size
        ):
            raise ValueError(
                "INT8 dimensions must be positive and in_features divisible by group_size"
            )
        self.register_buffer(
            "weight", torch.empty(out_features, in_features, dtype=torch.int8)
        )
        self.register_buffer(
            "weight_scale",
            torch.empty(out_features, in_features // group_size, dtype=torch.float32),
        )
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None
        )

    def forward(self, x: Tensor) -> Tensor:
        from sglang.kernels.ops.gemm.vidu_s3_int8 import int8_linear

        out = int8_linear(x, self.weight, self.weight_scale)
        return out if self.bias is None else out + self.bias


class W4A8Linear(nn.Module):
    """Sign-magnitude W4, G16 integer scales, per-channel scale and input smoothing.

    Each K128 block stores its first 64 columns in low nibbles and the next
    64 columns in high nibbles. The input dimension is padded to 128 in storage.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer(
            "weight", torch.empty(out_features, padded // 2, dtype=torch.uint8)
        )
        self.register_buffer(
            "group_scale", torch.empty(out_features, padded // 16, dtype=torch.uint8)
        )
        self.register_buffer(
            "channel_scale", torch.empty(out_features, dtype=torch.float32)
        )
        self.register_buffer("inv_smooth", torch.empty(padded, dtype=torch.float32))
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None
        )

    def forward(self, x: Tensor) -> Tensor:
        from sglang.kernels.ops.gemm.vidu_s3_w4a8 import w4a8_linear

        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected {self.in_features} input channels, got {x.shape[-1]}"
            )
        out = w4a8_linear(
            x, self.weight, self.group_scale, self.channel_scale, self.inv_smooth
        )
        return out if self.bias is None else out + self.bias


class GroupedW4A8Linear(nn.Module):
    """Complete expert matrices with a leading expert axis in the final state dict."""

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        super().__init__()
        if min(num_experts, in_features, out_features) <= 0:
            raise ValueError("Grouped W4A8 dimensions must be positive")
        self.in_features = in_features
        padded = (in_features + 127) // 128 * 128
        self.register_buffer(
            "weight",
            torch.empty(num_experts, out_features, padded // 2, dtype=torch.uint8),
        )
        self.register_buffer(
            "group_scale",
            torch.empty(num_experts, out_features, padded // 16, dtype=torch.uint8),
        )
        self.register_buffer(
            "channel_scale", torch.empty(num_experts, out_features, dtype=torch.float32)
        )
        self.register_buffer(
            "inv_smooth", torch.empty(num_experts, padded, dtype=torch.float32)
        )

    def forward(self, x: Tensor, routing, *, gather: bool = False) -> Tensor:
        from sglang.kernels.ops.moe.vidu_s3_moe import grouped_w4a8_linear

        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected {self.in_features} input channels, got {x.shape[-1]}"
            )
        return grouped_w4a8_linear(
            x,
            self.weight,
            self.group_scale,
            self.channel_scale,
            self.inv_smooth,
            routing,
            gather=gather,
        )
