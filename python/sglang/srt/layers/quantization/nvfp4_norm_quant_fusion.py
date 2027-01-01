# Copyright 2023-2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Opt-in helpers for fusing GemmaRMSNorm / GatedRMSNorm with NVFP4
static swizzled activation quantization for W4A4 FP4 linear projections."""

from __future__ import annotations

import os
from typing import Optional

import torch

from sglang.srt.runtime_context import get_forward, get_lora, get_platform
from sglang.srt.utils import print_info_once
from sglang.srt.utils.device import is_cuda


def _nvfp4_input_scale_attr(linear: Optional[torch.nn.Module]) -> Optional[str]:
    """Return the static input-scale attribute name if ``linear`` can consume
    prequantized (fp4, sf_swizzled) inputs from our SM100+ fused norm+NVFP4
    quantize kernels, otherwise None."""
    if linear is None or not is_cuda() or not get_platform().is_sm100:
        return None
    lora = get_lora()
    if lora.enable_lora or (lora.enable_lora is None and lora.lora_paths):
        return None
    # FlashInfer 4-over-6 uses a different block scale search.
    if os.getenv("FLASHINFER_NVFP4_4OVER6", "").strip().lower() not in {
        "",
        "0",
        "false",
        "off",
        "no",
    }:
        return None
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A4Fp4,
    )
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod

    quant_method = getattr(linear, "quant_method", None)
    scheme = getattr(linear, "scheme", None)
    if (
        isinstance(quant_method, ModelOptFp4LinearMethod)
        and quant_method.quant_mode == "w4a4"
    ):
        if quant_method.quant_config.is_awq:
            return None
        scale_attr = "input_scale_inv"
    elif isinstance(scheme, CompressedTensorsW4A4Fp4):
        scale_attr = "input_global_scale"
    else:
        return None
    if get_fp4_gemm_runner_backend().is_marlin():
        return None
    input_size = getattr(linear, "input_size_per_partition", 0)
    if input_size <= 0 or input_size % 64 != 0:
        return None
    return scale_attr


def can_enable_nvfp4_norm_quant_fusion(linear: Optional[torch.nn.Module]) -> bool:
    """Return True if ``linear`` can consume prequantized (fp4, sf_swizzled)
    inputs from our SM100+ fused norm+NVFP4 quantize kernels."""
    return _nvfp4_input_scale_attr(linear) is not None


def maybe_enable_nvfp4_norm_quant_fusion(linear: Optional[torch.nn.Module]) -> bool:
    """Mark ``linear`` as accepting prequantized NVFP4 tuples if eligible."""
    scale_attr = _nvfp4_input_scale_attr(linear)
    if scale_attr is None:
        return False
    linear._accepts_prequantized_fp4 = True
    linear._nvfp4_input_scale_attr = scale_attr
    print_info_once(
        "Enabled fused GemmaRMSNorm+NVFP4-quant for W4A4 FP4 linear inputs on SM100+."
    )
    return True


def get_nvfp4_input_scale(linear: torch.nn.Module) -> torch.Tensor:
    """Return the current FP32 static NVFP4 encode scale parameter for ``linear``."""
    return getattr(linear, linear._nvfp4_input_scale_attr)


def can_run_nvfp4_norm_quant(
    linear: torch.nn.Module,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> bool:
    """Runtime guard matching silu_fp4_quant_fusion's safety checks."""
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.is_contiguous()
        and (
            residual is None
            or (
                residual.dtype == torch.bfloat16
                and residual.shape == x.shape
                and residual.is_contiguous()
            )
        )
        and not get_forward().sp_active
        and not hasattr(linear, "base_layer")
        and linear.params_dtype == torch.bfloat16
    )
