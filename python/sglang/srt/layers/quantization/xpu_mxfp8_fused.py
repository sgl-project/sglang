"""XPU: hand an MXFP8 dense linear its activation already quantized by the
producer kernel (SwiGLU-clamp, RMSNorm) instead of a separate quant launch."""

from typing import Optional, Tuple

import torch

from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_mxfp8 import (
    CompressedTensorsW8A8MXFp8,
)


def takes_xpu_mxfp8_input(linear: torch.nn.Module) -> bool:
    """Whether ``linear`` runs the compressed-tensors MXFP8 XPU GEMM, which accepts
    an ``(e4m3 [M, K], e8m0 [M, K // 32])`` tuple as its input."""
    scheme = linear.__dict__.get("scheme")
    return isinstance(scheme, CompressedTensorsW8A8MXFp8) and scheme.use_native


def swiglu_clamp_mxfp8(
    gate_up: torch.Tensor, swiglu_limit: Optional[float]
) -> Tuple[torch.Tensor, torch.Tensor]:
    from sgl_kernel.mxfp8_act_quant import silu_and_mul_clamp_mxfp8

    return silu_and_mul_clamp_mxfp8(gate_up, swiglu_limit)


def rmsnorm_mxfp8(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """The bf16 RMSNorm output and its MXFP8 ``(q, scale)``."""
    from sgl_kernel.mxfp8_act_quant import rmsnorm_mxfp8 as _rmsnorm_mxfp8

    y, q, scale = _rmsnorm_mxfp8(x, weight, eps)
    return y, (q, scale)
