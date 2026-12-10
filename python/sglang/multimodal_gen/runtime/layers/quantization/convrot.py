# SPDX-License-Identifier: Apache-2.0
"""Fused forms of the ConvRot W8A8 linears, for the model files.

A fused form replaces a quantized linear and the glue around it by one op
chain with the same bits. Each form is a predicate and an apply function: the
model asks the predicate at the fusion site and keeps its plain chain where it
declines. The implementation is the one of the layers' quantization method
(``convrot_int8_jit`` or ``convrot_fp8_jit``); a form that only the FP8 kernels
implement declines every other layer.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from sglang.multimodal_gen.runtime.layers.linear import LinearBase
from sglang.multimodal_gen.runtime.layers.quantization.convrot_fp8_jit import (
    ConvRotFp8JitLinearMethod,
    OnePlusScale,
    apply_convrot_fp8_gelu_input,
    apply_convrot_fp8_layernorm_scale_input,
    apply_convrot_fp8_residual_gate_add,
    apply_convrot_fp8_rmsnorm_scale_input,
    apply_convrot_fp8_shared_input,
    apply_convrot_fp8_shared_input_out,
    apply_convrot_fp8_silu_mul_input,
    apply_convrot_fp8_silu_mul_input_residual_gate_add,
    apply_convrot_fp8_split_output,
    apply_convrot_fp8_zimage_qk_norm_rope,
    convrot_fp8_folds_layernorm_scale,
    convrot_fp8_folds_residual_gate_add,
    convrot_fp8_folds_rmsnorm_scale,
    convrot_fp8_folds_zimage_qk_norm_rope,
    convrot_fp8_folds_zimage_v_batch,
    convrot_fp8_fuses_gelu_input,
    convrot_fp8_fuses_silu_mul_input,
    convrot_fp8_shares_input,
    convrot_fp8_splits_output,
    convrot_fp8_zimage_qk_fold_unavailable_reason,
)
from sglang.multimodal_gen.runtime.layers.quantization.convrot_int8_jit import (
    apply_convrot_int8_gelu_input,
    apply_convrot_int8_shared_input,
    apply_convrot_int8_shared_input_out,
    convrot_int8_fuses_gelu_input,
    convrot_int8_shares_input,
)

__all__ = [
    "OnePlusScale",
    "apply_convrot_gelu_input",
    "apply_convrot_layernorm_scale_input",
    "apply_convrot_residual_gate_add",
    "apply_convrot_rmsnorm_scale_input",
    "apply_convrot_shared_input",
    "apply_convrot_shared_input_out",
    "apply_convrot_silu_mul_input",
    "apply_convrot_silu_mul_input_residual_gate_add",
    "apply_convrot_split_output",
    "apply_convrot_zimage_qk_norm_rope",
    "convrot_folds_layernorm_scale",
    "convrot_folds_residual_gate_add",
    "convrot_folds_rmsnorm_scale",
    "convrot_folds_zimage_qk_norm_rope",
    "convrot_folds_zimage_v_batch",
    "convrot_fuses_gelu_input",
    "convrot_fuses_silu_mul_input",
    "convrot_shares_input",
    "convrot_splits_output",
    "convrot_zimage_qk_fold_unavailable_reason",
]


def _is_fp8(layer: LinearBase) -> bool:
    # Called only after the form's predicate accepted the layers: FP8, else INT8.
    return isinstance(layer.quant_method, ConvRotFp8JitLinearMethod)


# Shared input: several projections of one tensor behind one rotate.
def convrot_shares_input(layers: Sequence[torch.nn.Module]) -> bool:
    """Whether ``apply_convrot_shared_input`` reproduces ``layer(x)`` for every
    layer in ``layers``: all of them run one ConvRot method at one group width."""
    return convrot_int8_shares_input(layers) or convrot_fp8_shares_input(layers)


def apply_convrot_shared_input(
    x: torch.Tensor, layers: Sequence[LinearBase]
) -> list[torch.Tensor]:
    """``[layer(x)[0] for layer in layers]`` with ``x`` rotated and quantized once."""
    if _is_fp8(layers[0]):
        return apply_convrot_fp8_shared_input(x=x, layers=layers)
    return apply_convrot_int8_shared_input(x=x, layers=layers)


def apply_convrot_shared_input_out(
    x: torch.Tensor, layers: Sequence[LinearBase], outs: Sequence[torch.Tensor]
) -> None:
    """``apply_convrot_shared_input`` written into ``outs``, one contiguous BF16
    slice per layer; ``x`` must be BF16."""
    if _is_fp8(layers[0]):
        apply_convrot_fp8_shared_input_out(x=x, layers=layers, outs=outs)
    else:
        apply_convrot_int8_shared_input_out(x=x, layers=layers, outs=outs)


# GELU input: the GELU(tanh) in front of a layer inside its rotate.
def convrot_fuses_gelu_input(layer: torch.nn.Module) -> bool:
    """Whether ``apply_convrot_gelu_input`` reproduces
    ``layer(F.gelu(x, approximate="tanh"))[0]``."""
    return convrot_int8_fuses_gelu_input(layer) or convrot_fp8_fuses_gelu_input(layer)


def apply_convrot_gelu_input(layer: LinearBase, x: torch.Tensor) -> torch.Tensor:
    """``layer(F.gelu(x, approximate="tanh"))[0]`` as one op."""
    if _is_fp8(layer):
        return apply_convrot_fp8_gelu_input(layer=layer, x=x)
    return apply_convrot_int8_gelu_input(layer=layer, x=x)


# The forms below exist in the FP8 kernels only, so each name is the FP8
# function itself: its predicate declines a layer of any other method.

# LayerNorm scale input: ``LayerNorm(x) * (1 + scale)`` inside the shared rotate.
convrot_folds_layernorm_scale = convrot_fp8_folds_layernorm_scale
apply_convrot_layernorm_scale_input = apply_convrot_fp8_layernorm_scale_input

# Split output: the parts of a packed projection as one GEMM each.
convrot_splits_output = convrot_fp8_splits_output
apply_convrot_split_output = apply_convrot_fp8_split_output

# RMSNorm scale input: Z-Image's ``RMSNorm(x) * scale`` inside the rotate of a
# split output.
convrot_folds_rmsnorm_scale = convrot_fp8_folds_rmsnorm_scale
apply_convrot_rmsnorm_scale_input = apply_convrot_fp8_rmsnorm_scale_input

# Z-Image q / k: their RMSNorm and RoPE in the epilogue of one GEMM, v
# optionally as its third batch; its module is built with the layers.
convrot_zimage_qk_fold_unavailable_reason = (
    convrot_fp8_zimage_qk_fold_unavailable_reason
)
convrot_folds_zimage_qk_norm_rope = convrot_fp8_folds_zimage_qk_norm_rope
convrot_folds_zimage_v_batch = convrot_fp8_folds_zimage_v_batch
apply_convrot_zimage_qk_norm_rope = apply_convrot_fp8_zimage_qk_norm_rope

# SiLU-mul input: the SwiGLU in front of a layer inside its rotate.
convrot_fuses_silu_mul_input = convrot_fp8_fuses_silu_mul_input
apply_convrot_silu_mul_input = apply_convrot_fp8_silu_mul_input

# Residual gate add: ``residual + layer(x) * gate`` in the GEMM epilogue, alone
# or behind the SiLU-mul input.
convrot_folds_residual_gate_add = convrot_fp8_folds_residual_gate_add
apply_convrot_residual_gate_add = apply_convrot_fp8_residual_gate_add
apply_convrot_silu_mul_input_residual_gate_add = (
    apply_convrot_fp8_silu_mul_input_residual_gate_add
)
