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
from __future__ import annotations

from typing import Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_forward
from sglang.srt.utils import print_info_once


def maybe_enable_silu_fp4_quant_fusion(mlp: torch.nn.Module) -> None:
    """Fuse SiLU+mul with down_proj's NVFP4 input quant. Kill switch: SGLANG_DISABLE_SILU_FP4_QUANT_FUSION=1."""
    if mlp.gate_up_proj is None:
        return
    if envs.SGLANG_DISABLE_SILU_FP4_QUANT_FUSION.get():
        return
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A4Fp4,
    )
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod

    gate_up, down = mlp.gate_up_proj, mlp.down_proj
    if (
        isinstance(gate_up.quant_method, ModelOptFp4LinearMethod)
        and gate_up.quant_method.quant_mode == "w4a4"
        and isinstance(down.quant_method, ModelOptFp4LinearMethod)
    ):
        # The fused producer does not apply AWQ's per-input-channel scale.
        if down.quant_method.quant_config.is_awq:
            return
    elif not (
        isinstance(gate_up.scheme, CompressedTensorsW4A4Fp4)
        and isinstance(down.scheme, CompressedTensorsW4A4Fp4)
    ):
        return
    # Marlin, the SM80-SM90 default, takes a floating-point input, not the tuple.
    if get_fp4_gemm_runner_backend().is_marlin():
        return
    # The fused kernel never writes the scale padding, which exists when K % 64 != 0.
    if mlp.down_proj.input_size_per_partition % 64 != 0:
        return
    try:
        from flashinfer import silu_and_mul_scaled_nvfp4_experts_quantize  # noqa: F401
    except ImportError:
        return
    mlp._enable_silu_fp4_quant_fusion = True
    mlp.down_proj._accepts_prequantized_fp4 = True
    print_info_once("Enabled fused SiLU+mul+FP4-quant for dense MLP down_proj input.")


def can_run_silu_fp4_quant_fusion(
    mlp: torch.nn.Module, gate_up: torch.Tensor | tuple
) -> bool:
    return (
        mlp._enable_silu_fp4_quant_fusion
        and not isinstance(gate_up, tuple)
        and gate_up.dim() == 2
        and not get_forward().sp_active  # the SP g-bar matmul needs a tensor
        and not hasattr(mlp.down_proj, "base_layer")  # LoRA reads the activation
        # Must follow the LoRA check: the wrapper has no params_dtype.
        and gate_up.dtype == mlp.down_proj.params_dtype
    )


def silu_and_mul_fp4_quant(
    mlp: torch.nn.Module, gate_up: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    from flashinfer import silu_and_mul_scaled_nvfp4_experts_quantize

    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A4Fp4,
    )

    # Final only after weight loading, hence lazy; the kernel needs it 1-D.
    if mlp._down_input_scale_inv_1d is None:
        down = mlp.down_proj
        if isinstance(down.scheme, CompressedTensorsW4A4Fp4):
            scale = down.input_global_scale
        else:
            scale = down.input_scale_inv
        mlp._down_input_scale_inv_1d = scale.reshape(1)
    num_tokens = gate_up.shape[0]
    masked_m = mlp._masked_m_cache.get(num_tokens)
    if masked_m is None:
        masked_m = torch.tensor([num_tokens], dtype=torch.int32, device=gate_up.device)
        mlp._masked_m_cache[num_tokens] = masked_m
    y_fp4, y_sf = silu_and_mul_scaled_nvfp4_experts_quantize(
        gate_up.unsqueeze(0),
        masked_m,
        mlp._down_input_scale_inv_1d,
    )
    # Expert-grouped 6-D scale swizzle -> the dense swizzled layout fp4_gemm expects.
    y_fp4 = y_fp4.squeeze(-1).view(torch.uint8)
    m_padded = y_sf.shape[2] * y_sf.shape[0] * y_sf.shape[3]  # m_blocks*32*4
    y_sf = y_sf.view(torch.uint8).permute(2, 4, 0, 1, 3, 5).reshape(m_padded, -1)
    return y_fp4, y_sf


def maybe_enable_geglu_fp4_quant_fusion(mlp: torch.nn.Module) -> None:
    """Fuse tanh-GeGLU with down_proj's NVFP4 input quant on Blackwell+."""
    mlp._enable_geglu_fp4_quant_fusion = False
    mlp._down_input_scale_inv_1d = None
    if mlp.gate_up_proj is None:
        return
    if envs.SGLANG_DISABLE_SILU_FP4_QUANT_FUSION.get():
        return
    import os

    if os.getenv("FLASHINFER_NVFP4_4OVER6", "").strip().lower() not in {
        "",
        "0",
        "false",
        "off",
        "no",
    }:
        return
    from sglang.srt.layers.activation import GeluAndMul
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A4Fp4,
    )
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod
    from sglang.srt.utils import get_device_capability, is_cuda

    if not is_cuda() or get_device_capability()[0] < 10:
        return
    act_fn = getattr(mlp, "act_fn", None)
    if not (isinstance(act_fn, GeluAndMul) and act_fn.approximate == "tanh"):
        return

    gate_up, down = mlp.gate_up_proj, mlp.down_proj
    if (
        isinstance(gate_up.quant_method, ModelOptFp4LinearMethod)
        and gate_up.quant_method.quant_mode == "w4a4"
        and isinstance(down.quant_method, ModelOptFp4LinearMethod)
    ):
        if down.quant_method.quant_config.is_awq:
            return
    elif not (
        isinstance(gate_up.scheme, CompressedTensorsW4A4Fp4)
        and isinstance(down.scheme, CompressedTensorsW4A4Fp4)
    ):
        return
    if get_fp4_gemm_runner_backend().is_marlin():
        return
    if mlp.down_proj.input_size_per_partition % 64 != 0:
        return
    mlp._enable_geglu_fp4_quant_fusion = True
    mlp.down_proj._accepts_prequantized_fp4 = True
    print_info_once("Enabled fused GeGLU+NVFP4-quant for dense MLP down_proj input.")


def can_run_geglu_fp4_quant_fusion(
    mlp: torch.nn.Module, gate_up: torch.Tensor | tuple
) -> bool:
    return (
        getattr(mlp, "_enable_geglu_fp4_quant_fusion", False)
        and not isinstance(gate_up, tuple)
        and gate_up.is_cuda
        and gate_up.dim() == 2
        and gate_up.dtype == torch.bfloat16
        and gate_up.is_contiguous()
        and gate_up.data_ptr() % 32 == 0
        and not torch.compiler.is_compiling()
        and not get_forward().sp_active
        and not hasattr(mlp.down_proj, "base_layer")
        and gate_up.dtype == mlp.down_proj.params_dtype
    )


def gelu_tanh_and_mul_fp4_quant(
    mlp: torch.nn.Module, gate_up: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.quantization.gelu_tanh_fp4_quant import (
        gelu_tanh_and_mul_nvfp4_quant,
    )
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A4Fp4,
    )

    if mlp._down_input_scale_inv_1d is None:
        down = mlp.down_proj
        if isinstance(getattr(down, "scheme", None), CompressedTensorsW4A4Fp4):
            scale = down.input_global_scale
        else:
            scale = down.input_scale_inv
        mlp._down_input_scale_inv_1d = scale.reshape(1)
    return gelu_tanh_and_mul_nvfp4_quant(gate_up, mlp._down_input_scale_inv_1d)
