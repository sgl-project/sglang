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

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)


@cache_once
def _jit_gelu_tanh_nvfp4_module():
    args = make_cpp_args(is_arch_support_pdl(), True)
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
    """Fuse tanh-GeGLU(gate_up) with NVFP4 quantization and 128x4 swizzled block-16 scales.

    Args:
        gate_up: [M, 2*K] contiguous BF16 CUDA tensor with K % 64 == 0 and 32B-aligned ptr.
        global_scale: [1] or scalar FP32 CUDA tensor (down_proj input_scale_inv / input_global_scale).

    Returns:
        (fp4_out [M, K//2] uint8, sf_out [round_up(M, 128), K//16] uint8)
    """
    m, two_k = gate_up.shape
    k = two_k // 2
    padded_m = ((m + 127) // 128) * 128
    fp4_out = torch.empty((m, k // 2), dtype=torch.uint8, device=gate_up.device)
    sf_out = torch.empty((padded_m, k // 16), dtype=torch.uint8, device=gate_up.device)
    if m > 0:
        _jit_gelu_tanh_nvfp4_module().run(
            gate_up, global_scale.reshape(1), fp4_out, sf_out
        )
    return fp4_out, sf_out
