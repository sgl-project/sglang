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
"""Opt-in helpers for fusing RMSNorm / GemmaRMSNorm / GatedRMSNorm with NVFP4
static swizzled activation quantization for W4A4 FP4 linear projections."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_forward, get_platform
from sglang.srt.utils import print_info_once
from sglang.srt.utils.device import is_cuda


def can_enable_nvfp4_norm_quant_fusion(linear: Optional[torch.nn.Module]) -> bool:
    """Return True if ``linear`` can consume prequantized (fp4, sf_swizzled)
    inputs from our SM100+ fused norm+NVFP4 quantize kernels."""
    if linear is None or not is_cuda() or not get_platform().is_sm100:
        return False
    if envs.SGLANG_DISABLE_NVFP4_NORM_QUANT_FUSION.get():
        return False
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
            return False
    elif not isinstance(scheme, CompressedTensorsW4A4Fp4):
        return False
    if get_fp4_gemm_runner_backend().is_marlin():
        return False
    input_size = getattr(linear, "input_size_per_partition", 0)
    if input_size <= 0 or input_size % 64 != 0:
        return False
    return True


def maybe_enable_nvfp4_norm_quant_fusion(linear: Optional[torch.nn.Module]) -> bool:
    """Mark ``linear`` as accepting prequantized NVFP4 tuples if eligible."""
    if not can_enable_nvfp4_norm_quant_fusion(linear):
        return False
    linear._accepts_prequantized_fp4 = True
    print_info_once(
        "Enabled fused RMSNorm+NVFP4-quant for W4A4 FP4 linear inputs on SM100+."
    )
    return True


def get_nvfp4_input_scale(linear: torch.nn.Module) -> torch.Tensor:
    """Return the cached 1-D FP32 static NVFP4 encode scale for ``linear``."""
    scale = getattr(linear, "_nvfp4_input_scale_1d", None)
    if scale is None:
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            CompressedTensorsW4A4Fp4,
        )

        if isinstance(getattr(linear, "scheme", None), CompressedTensorsW4A4Fp4):
            raw = linear.input_global_scale
        else:
            raw = linear.input_scale_inv
        scale = raw.reshape(1).contiguous()
        linear._nvfp4_input_scale_1d = scale
    return scale


def can_run_nvfp4_norm_quant(linear: torch.nn.Module, x: torch.Tensor) -> bool:
    """Runtime guard matching silu_fp4_quant_fusion's safety checks."""
    return (
        x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.is_contiguous()
        and not get_forward().sp_active
        and not hasattr(linear, "base_layer")
        and getattr(linear, "params_dtype", None) == torch.bfloat16
    )
