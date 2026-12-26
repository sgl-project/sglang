# SPDX-License-Identifier: Apache-2.0
"""SAIL W8A8 INT8 dense linear helpers and compressed-tensors linear scheme."""

from __future__ import annotations

from typing import Optional

import torch
from compressed_tensors.quantization import QuantizationStrategy

from sglang.kernels.ops.gemm.fp8_kernel import triton_scaled_mm
from sglang.kernels.ops.quantization.int8_kernel import (
    per_token_quant_int8,
    per_token_quant_int8_with_weight_scales,
)
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
    CompressedTensorsW8A8Int8,
)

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
        and k > 0
        and n > 0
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
    weight_scale_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``weight`` is a ``[K, N]`` view over contiguous ``[N, K]`` int8 storage;
    ``weight_scale`` is per-channel or indexed by ``weight_scale_idx``."""
    k, n = weight.shape
    if x.shape[-1] != k:
        raise ValueError(f"Expected input last dim {k}, got {x.shape[-1]}")
    output_shape = (*x.shape[:-1], n)
    x_2d = x.reshape(-1, k).contiguous()
    if x_2d.shape[0] == 0 or n == 0:
        return x.new_empty(output_shape)

    if weight_scale_idx is None:
        x_q, x_scale = per_token_quant_int8(x_2d)
    else:
        x_q, x_scale, weight_scale = per_token_quant_int8_with_weight_scales(
            x=x_2d, weight_scale=weight_scale, scale_idx=weight_scale_idx
        )

    if use_deepgemm and x.dtype == torch.bfloat16:
        from sglang.srt.hardware_backend.sail.deep_gemm.sail_fused_deepgemm_ops import (
            gemm_nt_i8i8bf16,
        )

        out = torch.empty(
            (x_q.shape[0], n),
            dtype=torch.bfloat16,
            device=x_q.device,
        )
        gemm_nt_i8i8bf16(x_q, x_scale, weight.t(), weight_scale, out)
        if bias is not None:
            out.add_(bias)
        return out.view(output_shape)

    # SAIL excludes CUTLASS int8_scaled_mm and torch._int_mm requires M > 16;
    # gemm_nt_i8i8bf16 writes BF16 only, so non-BF16 or unaligned calls use Triton.
    cross_dtype_bias = None
    if bias is not None:
        if bias.dtype == x.dtype:
            bias = bias.contiguous()
        else:
            cross_dtype_bias = bias
            bias = None
    out = triton_scaled_mm(
        x_q,
        weight,
        x_scale,
        weight_scale,
        x.dtype,
        bias,
    )
    if cross_dtype_bias is not None:
        out = (out + cross_dtype_bias).to(x.dtype)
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
        self._per_tensor = strategy == QuantizationStrategy.TENSOR

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs) -> None:
        super().create_weights(layer, *args, **kwargs)
        if self._per_tensor:
            layer.register_buffer(
                "weight_scale_idx",
                layer.weight.new_empty((layer.weight.shape[0], 1), dtype=torch.long),
                persistent=False,
            )
            ignored = tuple(getattr(layer, "_weight_checker_ignored_buffers", ()))
            if "weight_scale_idx" not in ignored:
                layer._weight_checker_ignored_buffers = (*ignored, "weight_scale_idx")

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Sharded loaders copy state_dict after this hook; cache only row indices.
        if self._per_tensor:
            for i, rows in enumerate(
                layer.weight_scale_idx.split(layer.logical_widths)
            ):
                rows.fill_(i)

        layer.input_scale = None
        layer.input_zero_point = None
        layer.azp_adj = None
        n, k = layer.weight.shape
        self.use_deepgemm = can_use_sail_deepgemm_int8_linear(k=k, n=n)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return sail_apply_w8a8_int8_linear(
            weight=layer.weight.detach().t(),
            weight_scale=layer.weight_scale.detach(),
            weight_scale_idx=layer.weight_scale_idx if self._per_tensor else None,
            x=x,
            use_deepgemm=self.use_deepgemm,
            bias=bias,
        )
