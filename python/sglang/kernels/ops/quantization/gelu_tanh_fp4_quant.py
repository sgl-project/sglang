# Copyright 2023-2026 SGLang Team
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
"""Fused tanh-approximated GeGLU + block-16 NVFP4 quantization (128x4 swizzled scales)."""

from __future__ import annotations

from typing import Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
    make_cpp_args,
)


@cache_once
def _jit_gelu_tanh_nvfp4_module():
    if not current_arch().is_sm_at_least(10):
        raise RuntimeError("gelu_tanh_and_mul_nvfp4_quant requires NVIDIA CUDA SM100+")
    args = make_cpp_args(current_arch().supports_pdl, True)
    return load_jit(
        "gelu_tanh_and_mul_nvfp4_quant",
        *args,
        cuda_files=["elementwise/gelu_tanh_and_mul_nvfp4_quant.cuh"],
        cuda_wrappers=[("run", f"gelu_tanh_and_mul_nvfp4_quant::Kernel<{args}>::run")],
        extra_cuda_cflags=["-DENABLE_BF16", "-DENABLE_FP4"],
        extra_dependencies=["flashinfer", "flashinfer_nv_internal"],
    )


def gelu_tanh_and_mul_nvfp4_quant(
    gate_up: torch.Tensor, global_scale: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack BF16 [M, 2*K] GeGLU into NVFP4 with 128x4 swizzled scales.

    Input rows must be contiguous and 32-byte aligned, with K divisible by 64.
    """
    mod = _jit_gelu_tanh_nvfp4_module()
    m, two_k = gate_up.shape
    k = two_k // 2
    padded_m = ((m + 127) // 128) * 128
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=gate_up.device)
    sf_out = torch.empty((padded_m, k // 16), dtype=torch.uint8, device=gate_up.device)
    mod.run(gate_up, global_scale.reshape(1), fp4_out, sf_out)
    return fp4_out, sf_out
