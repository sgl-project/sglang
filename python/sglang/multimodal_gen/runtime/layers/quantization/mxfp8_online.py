# SPDX-License-Identifier: Apache-2.0
"""Online MXFP8 for diffusion linears: ``--quantization mxfp8`` on a bf16 checkpoint.

Weights quantize at load to e4m3 with one E8M0 scale per 32 elements along K
(scales in the cuBLASLt 128x4 swizzled layout, ``mxfp8_quantize_swizzled``);
activations take the same block quant per call unless the producer hands over
a prequantized ``(fp8, swizzled scales)`` tuple; the GEMM is cuBLASLt's
block-scaled ``torch.nn.functional.scaled_mm``. Layers with K not a multiple
of 32, N not a multiple of 16, non-bf16 params, or pre-Blackwell GPUs keep
the per-channel fp8 path.
"""

import logging
from typing import Optional

import torch
from torch.nn import Module

from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8LinearMethod
from sglang.multimodal_gen.runtime.platforms import current_platform

logger = logging.getLogger(__name__)

_E8M0 = torch.float8_e8m0fnu
# Latched on the first biased SM100/SM103 call outside CUDA-graph capture:
# True when cuBLASLt BlockWise1x32 scaled_mm fuses bias natively, False when
# bias must be added after the GEMM.
_MXFP8_FUSED_BIAS_SUPPORTED: Optional[bool] = None


def _is_cuda_graph_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _is_unsupported_bias_error(exc: Exception) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return False
    if isinstance(exc, NotImplementedError):
        return True
    msg = str(exc).lower()
    if "out of memory" in msg or "cuda error" in msg:
        return False
    return "bias" in msg and any(
        tok in msg
        for tok in (
            "not supported",
            "unsupported",
            "invalid",
            "not implemented",
            "epilogue",
        )
    )


def mxfp8_scaled_mm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    bias: Optional[torch.Tensor],
    output_dtype: torch.dtype,
) -> torch.Tensor:
    global _MXFP8_FUSED_BIAS_SUPPORTED
    from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

    def _run(fused_bias: Optional[torch.Tensor]) -> torch.Tensor:
        return scaled_mm(
            a,
            weight.t(),
            scale_a=a_scale,
            scale_recipe_a=ScalingType.BlockWise1x32,
            swizzle_a=SwizzleType.SWIZZLE_32_4_4,
            scale_b=weight_scale,
            scale_recipe_b=ScalingType.BlockWise1x32,
            swizzle_b=SwizzleType.SWIZZLE_32_4_4,
            bias=fused_bias,
            output_dtype=output_dtype,
        )

    if bias is None:
        return _run(None)

    bias_epilogue_ok = (
        output_dtype in (torch.bfloat16, torch.float16) and bias.dtype == output_dtype
    )
    if bias_epilogue_ok and _MXFP8_FUSED_BIAS_SUPPORTED is True:
        return _run(bias if bias.is_contiguous() else bias.contiguous())
    if (
        bias_epilogue_ok
        and _MXFP8_FUSED_BIAS_SUPPORTED is None
        and not _is_cuda_graph_capturing()
    ):
        try:
            out = _run(bias if bias.is_contiguous() else bias.contiguous())
        except (RuntimeError, NotImplementedError) as exc:
            if not _is_unsupported_bias_error(exc):
                raise
            _MXFP8_FUSED_BIAS_SUPPORTED = False
            logger.info(
                "cuBLASLt MXFP8 scaled_mm rejected fused bias (%s); "
                "falling back to post-GEMM bias add",
                exc,
            )
        else:
            _MXFP8_FUSED_BIAS_SUPPORTED = True
            return out

    out = _run(None)
    return out + (bias if bias.dtype == out.dtype else bias.to(out.dtype))


class MXFP8OnlineLinearMethod(Fp8LinearMethod):
    def __init__(self, quant_config) -> None:
        super().__init__(quant_config)
        # SRTFp8Config(use_mxfp8) sets a block size; the fallback path loads bf16
        self.block_quant = False

    def process_weights_after_loading(self, layer: Module) -> None:
        from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
            can_use_mxfp8_swizzled,
            mxfp8_quantize_swizzled,
        )

        layer.mxfp8 = (
            not self.use_marlin
            and can_use_mxfp8_swizzled(layer.weight)
            and current_platform.is_cuda()
            and torch.cuda.get_device_capability(layer.weight.device)[0] in (10, 12)
            and layer.weight.shape[0] % 16 == 0
        )
        if not layer.mxfp8:
            super().process_weights_after_loading(layer)
            return
        qweight, scale = mxfp8_quantize_swizzled(layer.weight.data.contiguous())
        layer.weight = torch.nn.Parameter(qweight, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scale.view(_E8M0), requires_grad=False)
        layer.input_scale = None

    def accepts_mxfp8_input(self, layer: Module) -> bool:
        return bool(layer.mxfp8)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | tuple,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not layer.mxfp8:
            return super().apply(layer, x, bias)
        if isinstance(x, tuple):
            if len(x) == 3:
                a, a_scale, output_dtype = x
            elif len(x) == 2:
                a, a_scale = x
                output_dtype = (
                    bias.dtype
                    if bias is not None
                    and bias.dtype in (torch.bfloat16, torch.float16)
                    else torch.bfloat16
                )
            else:
                raise ValueError(
                    f"Expected prequantized MXFP8 tuple of length 2 or 3, got {len(x)}"
                )
            a_scale = a_scale.view(_E8M0)
            lead = a.shape[:-1]
        else:
            from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
                mxfp8_quantize_swizzled,
            )

            lead, output_dtype = x.shape[:-1], x.dtype
            a, a_scale = mxfp8_quantize_swizzled(
                x.reshape(-1, x.shape[-1]).contiguous()
            )
            a_scale = a_scale.view(_E8M0)
        out = mxfp8_scaled_mm(
            a.reshape(-1, a.shape[-1]),
            a_scale,
            layer.weight,
            layer.weight_scale,
            bias=bias,
            output_dtype=output_dtype,
        )
        return out.view(*lead, out.shape[-1])


__all__ = ["MXFP8OnlineLinearMethod", "mxfp8_scaled_mm"]
