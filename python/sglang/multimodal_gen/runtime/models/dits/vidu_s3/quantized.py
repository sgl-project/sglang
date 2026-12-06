# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/modules/quantized.py).
"""Final inference weight formats. These layers never quantize or repack weights."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def hold_int8_weights_in_bf16(model: nn.Module, device: torch.device) -> None:
    """On SM103, keep every Int8Linear weight's INT8 values in BF16.

    BF16 represents -127..127 exactly, and the BF16 kernel returns the same
    bits as the INT8 kernel. It costs one extra byte per weight.
    """
    from sglang.kernels.ops.gemm.vidu_s3_int8 import exact_bf16_supported

    if not exact_bf16_supported(device):
        return
    for module in model.modules():
        if isinstance(module, Int8Linear) and module.weight.dtype == torch.int8:
            module.weight = module.weight.to(torch.bfloat16)


class Int8Linear(nn.Module):
    """Groupwise W8A8 with [out_features, in_features / group_size] FP32 scales.

    ``weight`` holds INT8 values, stored as INT8 or, after
    ``hold_int8_weights_in_bf16``, as BF16.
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


class DequantizedLinear(nn.Module):
    """Dense copy of an Int8Linear: weight * group scale, rounded once to dtype.

    Selected by ``--component-precisions <component>=bf16``. Activations are no
    longer quantized, so outputs differ from the native W8A8 checkpoint path.
    """

    def __init__(self, source: Int8Linear, dtype: torch.dtype):
        super().__init__()
        n, k = source.weight.shape
        groups = source.weight_scale.shape[1]
        weight = (
            source.weight.float().view(n, groups, k // groups)
            * source.weight_scale[..., None]
        ).view(n, k)
        self.weight = nn.Parameter(weight.to(dtype), requires_grad=False)
        self.bias = source.bias

    def forward(self, x: Tensor) -> Tensor:
        return torch.nn.functional.linear(x, self.weight, self.bias)


def dequantize_int8_linears(model: nn.Module, dtype: torch.dtype) -> int:
    """Replace every Int8Linear in model with a DequantizedLinear; return the count."""
    replaced = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, Int8Linear):
                setattr(module, name, DequantizedLinear(child, dtype))
                replaced += 1
    return replaced


class W4A8Linear(nn.Module):
    """Sign-magnitude W4, G16 integer scales, per-channel scale and input smoothing.

    Each K128 block stores its first 64 columns in low nibbles and the next
    64 columns in high nibbles. The input dimension is padded to 128 in storage.

    ``slices > 1`` holds several row-parallel export slices on one device: each
    slice keeps its own scales and smoothing over its own input band, and the
    partial products are summed as the tensor-parallel all-reduce would.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        slices: int = 1,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or slices <= 0:
            raise ValueError("W4A8 dimensions must be positive")
        self.in_features, self.slices = in_features, slices
        padded = (in_features + 127) // 128 * 128
        lead = (slices,) if slices > 1 else ()
        self.register_buffer(
            "weight", torch.empty(*lead, out_features, padded // 2, dtype=torch.uint8)
        )
        self.register_buffer(
            "group_scale",
            torch.empty(*lead, out_features, padded // 16, dtype=torch.uint8),
        )
        self.register_buffer(
            "channel_scale", torch.empty(*lead, out_features, dtype=torch.float32)
        )
        self.register_buffer(
            "inv_smooth", torch.empty(*lead, padded, dtype=torch.float32)
        )
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=dtype)) if bias else None
        )

    def forward(self, x: Tensor) -> Tensor:
        from sglang.kernels.ops.gemm.vidu_s3_w4a8 import w4a8_linear

        if self.slices > 1:
            if x.shape[-1] != self.slices * self.in_features:
                raise ValueError(
                    f"Expected {self.slices * self.in_features} input channels, got {x.shape[-1]}"
                )
            out = None
            for i, part in enumerate(x.split(self.in_features, dim=-1)):
                partial = w4a8_linear(
                    part,
                    self.weight[i],
                    self.group_scale[i],
                    self.channel_scale[i],
                    self.inv_smooth[i],
                ).float()
                out = partial if out is None else out.add_(partial)
            out = out.to(x.dtype)
            return out if self.bias is None else out + self.bias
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

    def __init__(
        self, num_experts: int, in_features: int, out_features: int, *, slices: int = 1
    ):
        super().__init__()
        if min(num_experts, in_features, out_features, slices) <= 0:
            raise ValueError("Grouped W4A8 dimensions must be positive")
        self.in_features, self.slices = in_features, slices
        padded = (in_features + 127) // 128 * 128
        lead = (slices,) if slices > 1 else ()
        self.register_buffer(
            "weight",
            torch.empty(
                *lead, num_experts, out_features, padded // 2, dtype=torch.uint8
            ),
        )
        self.register_buffer(
            "group_scale",
            torch.empty(
                *lead, num_experts, out_features, padded // 16, dtype=torch.uint8
            ),
        )
        self.register_buffer(
            "channel_scale",
            torch.empty(*lead, num_experts, out_features, dtype=torch.float32),
        )
        self.register_buffer(
            "inv_smooth", torch.empty(*lead, num_experts, padded, dtype=torch.float32)
        )

    def forward(self, x: Tensor, routing, *, gather: bool = False) -> Tensor:
        from sglang.kernels.ops.moe.vidu_s3_moe import grouped_w4a8_linear

        if self.slices > 1:
            out = None
            for i, part in enumerate(x.split(self.in_features, dim=-1)):
                partial = grouped_w4a8_linear(
                    part,
                    self.weight[i],
                    self.group_scale[i],
                    self.channel_scale[i],
                    self.inv_smooth[i],
                    routing,
                    gather=gather,
                ).float()
                out = partial if out is None else out.add_(partial)
            return out.to(x.dtype)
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
