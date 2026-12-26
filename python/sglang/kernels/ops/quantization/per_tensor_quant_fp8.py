from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def per_tensor_quant_fp8_module(is_static: bool, dtype: torch.dtype) -> Module:
    args = make_cpp_args(is_static, dtype)
    return load_jit(
        "per_tensor_quant_fp8",
        *args,
        cuda_files=["gemm/per_tensor_quant_fp8.cuh"],
        cuda_wrappers=[("per_tensor_quant_fp8", f"per_tensor_quant_fp8<{args}>")],
    )


@register_custom_op(
    op_name="per_tensor_quant_fp8",
    mutates_args=["output_q", "output_s"],
)
def per_tensor_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    is_static: bool = False,
) -> None:
    """Per-tensor quantization to FP8 E4M3 format.

    Tensors must be contiguous on GPU. When ``input.numel() >= 16 // input.element_size()``,
    ``input`` must be 16-byte aligned and ``output_q`` must be
    ``16 // input.element_size()``-byte aligned (8 bytes for float16/bfloat16, 4 bytes for
    float32); smaller tensors run the scalar tail without vector alignment requirements.
    Zero-element tensors are a no-op and leave ``output_s`` unchanged.

    In dynamic mode (``is_static=False``), the caller must zero-initialise ``output_s``;
    all-zero inputs leave ``output_s == 0`` with signed-zero outputs, and positive dynamic
    scales are clamped to float32 ``denorm_min`` (``2^-149``) so subnormal inputs do not
    underflow the scale to zero. Under static zero scale (``+/-0``), ``+/-0`` elements stay
    signed zero while non-zero elements saturate to signed ``+/-448``. The scale sign
    contributes to the result sign, including for zero inputs. ``NaN`` maps to ``+448``.
    For tiny non-zero scales whose reciprocal overflows float32, the kernel prescales
    input and scale by ``2^32`` and divides in float32 with round-to-nearest-even before
    converting to FP8. Input values that overflow during prescaling saturate to signed
    ``+/-448``.

    Args:
        input: Contiguous input tensor to quantize (float32, float16, or bfloat16).
        output_q: Contiguous output quantized tensor (fp8_e4m3) matching ``input`` numel.
        output_s: Output scale tensor (float32 scalar or 1D tensor with 1 element).
        is_static: If True, assumes scale is pre-computed and skips absmax computation.
    """
    module = per_tensor_quant_fp8_module(is_static, input.dtype)
    module.per_tensor_quant_fp8(input.view(-1), output_q.view(-1), output_s.view(-1))


@cache_once
def _jit_per_tensor_absmax_fp8_module(dtype: torch.dtype) -> Module:
    args = make_cpp_args(dtype)
    return load_jit(
        "per_tensor_absmax_fp8",
        *args,
        cuda_files=["gemm/per_tensor_quant_fp8.cuh"],
        cuda_wrappers=[("per_tensor_absmax_fp8", f"per_tensor_absmax_fp8<{args}>")],
    )


@register_custom_op(
    op_name="per_tensor_absmax_fp8",
    mutates_args=["output_s"],
)
def per_tensor_absmax_fp8(
    input: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    """Compute scale = max(abs(input)) / fp8_e4m3_max via atomic-max reduction.

    The caller must zero-initialise ``output_s`` before the call (the kernel
    uses ``atomic_max`` across blocks, so starting from 0 is required).
    ``input`` must be contiguous and 16-byte aligned when
    ``input.numel() >= 16 // input.element_size()``; smaller tensors use the
    scalar tail without vector alignment requirements. Zero-element tensors are
    a no-op and leave ``output_s`` unchanged. Positive dynamic scales are
    clamped to float32 ``denorm_min`` (``2^-149``) so subnormal inputs do not
    underflow to zero, while all-zero inputs leave ``output_s == 0``.

    Args:
        input: Contiguous input tensor (float16, bfloat16, or float32). Any shape.
        output_s: Pre-allocated float32 tensor of shape (1,), zero-initialised.
    """
    module = _jit_per_tensor_absmax_fp8_module(input.dtype)
    module.per_tensor_absmax_fp8(input.view(-1), output_s.view(-1))
