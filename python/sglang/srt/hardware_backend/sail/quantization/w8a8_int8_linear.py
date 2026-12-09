# SPDX-License-Identifier: Apache-2.0
"""SAIL W8A8 INT8 dense linear helpers and compressed-tensors linear scheme."""

from __future__ import annotations

from typing import Optional

import torch
from compressed_tensors.quantization import QuantizationStrategy
from torch.nn import Parameter

from sglang.kernels.ops.gemm.fp8_kernel import triton_scaled_mm
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
    CompressedTensorsW8A8Int8,
)
from sglang.srt.layers.quantization.utils import convert_to_channelwise

__all__ = [
    "SAILCompressedTensorsW8A8Int8",
    "can_use_sail_deepgemm_int8_linear",
    "sail_apply_w8a8_int8_linear",
]

# PPU DeepGEMM gemm_nt_i8i8bf16 AIU vector loads require 16-element int8
# alignment on N and K.
_DEEPGEMM_INT8_ALIGNMENT = 16


def can_use_sail_deepgemm_int8_linear(*, k: int, n: int) -> bool:
    return (
        deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and envs.SGLANG_SAIL_DEEPGEMM_DENSE.get()
        and k % _DEEPGEMM_INT8_ALIGNMENT == 0
        and n % _DEEPGEMM_INT8_ALIGNMENT == 0
    )


def sail_apply_w8a8_int8_linear(
    *,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x: torch.Tensor,
    use_deepgemm: bool,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``weight`` is a ``[K, N]`` view over contiguous ``[N, K]`` int8 storage;
    ``weight_scale`` is contiguous ``[N, 1]`` float32."""
    k, n = weight.shape
    output_shape = (*x.shape[:-1], n)
    x_2d = x.reshape(-1, k)
    if x_2d.shape[0] == 0:
        return x.new_empty(output_shape)

    x_q, x_scale = per_token_quant_int8(x_2d.contiguous())

    if use_deepgemm:
        from sglang.srt.hardware_backend.sail.deep_gemm.sail_fused_deepgemm_ops import (
            gemm_nt_i8i8bf16,
        )

        out = torch.empty(
            (x_q.shape[0], n),
            dtype=torch.bfloat16,
            device=x_q.device,
        )
        gemm_nt_i8i8bf16(x_q, x_scale, weight.t(), weight_scale, out)
        out = out.to(x.dtype)
        if bias is not None:
            out.add_(bias)
        return out.view(output_shape)

    # SAIL excludes CUTLASS int8_scaled_mm and torch._int_mm requires M > 16,
    # so unaligned shapes or disabled DeepGEMM dense fall back to Triton.
    out = triton_scaled_mm(
        x_q,
        weight,
        x_scale,
        weight_scale,
        x.dtype,
        bias,
    )
    return out.view(output_shape)


class SAILCompressedTensorsW8A8Int8(CompressedTensorsW8A8Int8):
    """Dynamic symmetric per-token W8A8 INT8 compressed-tensors linear on SAIL."""

    def __init__(
        self,
        *,
        strategy: str,
        is_static_input_scheme: bool,
        input_symmetric: bool,
    ):
        if is_static_input_scheme or not input_symmetric:
            raise NotImplementedError(
                "SAIL compressed-tensors W8A8 INT8 supports only dynamic "
                "symmetric per-token activations."
            )
        super().__init__(
            strategy=strategy,
            is_static_input_scheme=False,
            input_symmetric=True,
        )
        self.use_deepgemm = False

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.strategy == QuantizationStrategy.TENSOR:
            weight_scale = convert_to_channelwise(
                weight_scale=layer.weight_scale.data,
                logical_widths=layer.logical_widths,
            )
        else:
            weight_scale = layer.weight_scale.data

        layer.weight = Parameter(layer.weight.t(), requires_grad=False)
        layer.weight_scale = Parameter(weight_scale, requires_grad=False)
        layer.input_scale = None
        layer.input_zero_point = None
        layer.azp_adj = None
        k, n = layer.weight.shape
        self.use_deepgemm = can_use_sail_deepgemm_int8_linear(k=k, n=n)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return sail_apply_w8a8_int8_linear(
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            x=x,
            use_deepgemm=self.use_deepgemm,
            bias=bias,
        )
