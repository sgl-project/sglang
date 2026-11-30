# Copyright 2023-2024 SGLang Team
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
"""Kimi-K3 ROCm weight preparation for Quark checkpoints.

Quark serializes K3 as per-output-channel FP8, which is not the layout the
AITER kernels want. The conversions live here; ``kimi_k3.py`` calls every entry
point behind ``_is_hip`` and keeps the checkpoint's own layout otherwise.
"""

from typing import Optional, Union

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.utils import print_info_once, print_warning_once


def _k3_channel_fp8_to_bf16(module: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """Dequantize a per-output-channel FP8 weight to dense bf16.

    The aiter batched absorb GEMM takes ``w_scale`` as a single scalar, so a
    per-channel vector cannot reach it. This dequant (~0.12% weight error on K3)
    is the absorb's BF16 path; k3_kv_b_for_absorb picks it or the per-tensor
    FP8 requant (~2.3%, worst channel ~3.8%).

    Must run while dim 0 is still the channel axis weight_scale indexes, i.e.
    before the kv_b_proj head split.
    """
    weight_scale = module.weight_scale
    # Per-channel scale is 1D [out]; reshape so it broadcasts against [out, in].
    if weight_scale.dim() == 1:
        weight_scale = weight_scale.view(-1, 1)
    return (weight.to(torch.float32) * weight_scale.to(torch.float32)).to(
        torch.bfloat16
    )


def k3_fused_decode_f_b_weight(f_b_proj: nn.Module) -> Optional[torch.Tensor]:
    """Dense f_b for the fused KDA decode, which takes no weight scale;
    a Quark FP8 f_b becomes a BF16 copy, or None once it is post-processed."""
    from sglang.srt.layers.quantization.quark.quark import QuarkLinearMethod
    from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8

    weight = f_b_proj.weight.data
    if not (
        isinstance(f_b_proj.quant_method, QuarkLinearMethod)
        and isinstance(f_b_proj.scheme, QuarkW8A8Fp8)
        and f_b_proj.scheme.weight_qscheme == "per_channel"
    ):
        return weight
    # ShardedStateLoader and RemoteModelLoader post-process it before post_load_weights;
    # its transposed (maybe shuffled) dim 0 no longer indexes weight_scale.
    if (
        weight.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
        or weight.shape[0] != f_b_proj.weight_scale.shape[0]
    ):
        print_warning_once(
            "Kimi-K3 fused KDA decode not armed: the Quark f_b was already "
            "post-processed for its FP8 GEMM; decode runs the unfused chain"
        )
        return None
    return _k3_channel_fp8_to_bf16(f_b_proj, weight)


def k3_kv_b_for_absorb(
    *, module: nn.Module, w_scale: Union[float, torch.Tensor]
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """kv_b for the MLA absorb BMMs, [out, in], from a per-channel FP8 kv_b_proj.

    With SGLANG_OPT_HIP_K3_MLA_ABSORB_FP8 set and an absorb that runs FP8
    weights on AITER's a8w8 BMM (gfx950), requantize to per-tensor FP8 and
    return its scalar scale. Otherwise return dense BF16 and no scale. Must run
    before the kv_b head split. The scale is written into w_scale when it is
    already a tensor, since captured CUDA graphs keep its storage across reloads.
    """
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
        rocm_absorb_bmm_runs_fp8,
    )

    weight = _k3_channel_fp8_checkpoint_weight(module)
    # Where the absorb would dequantize an FP8 w_kc/w_vc back to BF16,
    # the lossy requant would buy nothing.
    if not (
        envs.SGLANG_OPT_HIP_K3_MLA_ABSORB_FP8.get()
        and rocm_absorb_bmm_runs_fp8(weight.dtype)
    ):
        return _k3_channel_fp8_to_bf16(module=module, weight=weight), None

    from sglang.srt.layers.quantization.fp8_utils import (
        channel_quant_to_tensor_quant,
    )

    weight, scale = channel_quant_to_tensor_quant(
        x_q_channel=weight, x_s=module.weight_scale
    )
    print_info_once(
        "Kimi-K3 MLA absorb: running AITER's a8w8 BMM on a per-tensor FP8 requant "
        "of kv_b_proj (SGLANG_OPT_HIP_K3_MLA_ABSORB_FP8)."
    )
    if isinstance(w_scale, torch.Tensor):
        w_scale.copy_(scale)
        return weight, w_scale
    return weight, scale


def _k3_channel_fp8_checkpoint_weight(module: nn.Module) -> torch.Tensor:
    # module.weight as [out, in], undoing QuarkW8A8Fp8's post-processing if it ran;
    # loaders that restore a processed state hand post_load_weights its [in, out] view.
    weight = module.weight.data
    if not _is_processed_quark_channel_fp8(module):
        return weight
    from sglang.srt.layers.quantization.fp8_utils import (
        unshuffle_aiter_fp8_weight,
        use_aiter_bpreshuffle_gemm,
    )

    weight = weight.t()
    # QuarkW8A8Fp8 preshuffles on this same predicate of the [out, in] row count.
    if use_aiter_bpreshuffle_gemm(weight.shape[0]):
        weight = unshuffle_aiter_fp8_weight(weight)
    return weight


def _is_quark_channel_fp8_scheme(module: nn.Module) -> bool:
    # Quark per-channel FP8 with dynamic activations, in any weight layout.
    from sglang.srt.layers.quantization.quark.quark import QuarkLinearMethod
    from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8

    return (
        isinstance(module.quant_method, QuarkLinearMethod)
        and isinstance(module.scheme, QuarkW8A8Fp8)
        and module.scheme.weight_qscheme == "per_channel"
        and not module.scheme.is_static_input_scheme
    )


def _is_quark_channel_fp8(module: nn.Module) -> bool:
    # Quark per-channel FP8 with dynamic activations, before post-processing.
    if not _is_quark_channel_fp8_scheme(module):
        return False
    weight, scale = module.weight, module.weight_scale
    return (
        weight.dim() == 2
        and weight.dtype == torch.float8_e4m3fn
        and isinstance(scale, torch.Tensor)
        and scale.numel() == weight.shape[0]
    )


def _is_processed_quark_channel_fp8(module: nn.Module) -> bool:
    # QuarkW8A8Fp8.process_weights_after_loading leaves a transposed [in, out] view.
    weight = module.weight
    return (
        _is_quark_channel_fp8_scheme(module)
        and weight.dim() == 2
        and weight.shape[1] > 1
        and weight.stride(1) != 1
    )
