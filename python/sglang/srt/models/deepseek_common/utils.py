# Copyright 2026 SGLang Team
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
import logging
from typing import Optional

import torch

from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.environ import envs
from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_device_sm,
    get_hip_version,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_mlu,
    is_musa,
    is_npu,
    is_nvidia_cublas_version_ge_12_9,
    is_sail,
    is_xpu,
)

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_mlu = is_mlu()
_is_npu = is_npu()
_is_musa = is_musa()
_is_sail = is_sail()
_is_fp8_fnuz = is_fp8_fnuz()
_use_aiter = envs.SGLANG_USE_AITER.get() and _is_hip
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_xpu = is_xpu()
_device_sm = get_device_sm()
_is_gfx95_supported = is_gfx95_supported()
# gfx1250 reuses the gfx95 (CDNA4) code paths for MXFP4 q/k-norm kernels, but it
# runs sglang's rope modules, which lack the separate cos_cache/sin_cache buffers
# the gfx95 fused-rope decode path expects. This flag lets gfx1250 carve out of
# that fused-rope path.
_is_gfx1250_supported = is_gfx1250_supported()
_use_aiter_gfx95 = _use_aiter and _is_gfx95_supported
_use_aiter_bpreshuffle_gfx95 = _use_aiter_gfx95 and get_hip_version() >= (7, 2, 0)

_is_cublas_ge_129 = is_nvidia_cublas_version_ge_12_9()

logger = logging.getLogger(__name__)

NVFP4_CKPT_FP8_ATTN_QUANT_MODULES = ["q_b_proj"]

FORWARD_ABSORB_CORE_ATTENTION_BACKENDS = [
    "fa3",
    "fa4",
    "dsa",
    "flashinfer",
    "trtllm_mla",
    "cutedsl_mla",
    "ascend",
    "intel_xpu",
]
if _is_sail:
    # SailFlashMLABackend takes the absorbed q/k split into nope and rope parts.
    FORWARD_ABSORB_CORE_ATTENTION_BACKENDS.append("flashmla")


def _is_block_scale_fp8(proj: torch.nn.Module) -> bool:
    """Return True if proj uses block-scale fp8 quantization.

    Per-channel fp8 has weight_scale shape [N, 1] (one scale per output row).
    Block-scale fp8 has weight_scale shape [N, K/block_size] (multiple columns);
    Fp8LinearMethod stores it as an fp32 weight_scale_inv instead, and only its
    [128, 128] blocks match the fused kernels' 128-wide activation groups.
    The fused gfx95 kernels (fused_rms_fp8_group_quant, fused_flatten_fp8_group_quant)
    are only compatible with block-scale layouts — per-channel layers must fall
    through to the plain bf16 path instead.
    """
    if not hasattr(proj, "weight") or proj.weight.dtype != torch.float8_e4m3fn:
        return False
    weight_scale = getattr(proj, "weight_scale_inv", None)
    if weight_scale is not None:
        block_size = getattr(
            getattr(proj, "quant_method", None), "weight_block_size", None
        )
        if weight_scale.dtype != torch.float32 or list(block_size or ()) != [128, 128]:
            return False
    if weight_scale is None:
        weight_scale = getattr(proj, "weight_scale", None)
    if weight_scale is None or weight_scale.dim() != 2:
        return False
    return weight_scale.shape[-1] > 1


def awq_dequantize_func():
    """
    Get the AWQ dequantize function for the current device

    Return:
        - The AWQ dequantize function for the current device.
        - None if the current device is not supported.
    """
    if _is_cuda:
        from sglang.kernels.kernel_api_logging import debug_kernel_api
        from sglang.kernels.ops.quantization.awq_dequantize import awq_dequantize

        return debug_kernel_api(awq_dequantize, op_name="DeepseekCommon.awq_dequantize")
    elif _is_hip:
        from sglang.kernels.kernel_api_logging import debug_kernel_api
        from sglang.kernels.ops.quantization.awq_triton import (
            awq_dequantize_triton as awq_dequantize,
        )

        return debug_kernel_api(awq_dequantize, op_name="DeepseekCommon.awq_dequantize")
    elif _is_npu:
        from sglang.kernels.kernel_api_logging import debug_kernel_api
        from sglang.kernels.ops.quantization.awq_triton import (
            awq_dequantize_decomposition as awq_dequantize,
        )

        return debug_kernel_api(awq_dequantize, op_name="DeepseekCommon.awq_dequantize")
    else:
        return None


def enable_nextn_moe_bf16_cast_to_fp8(
    quant_config: Optional[QuantizationConfig],
) -> bool:
    return (
        envs.SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE.get()
        and quant_config is not None
        and quant_config.get_name() == "modelopt_fp4"
        and get_moe_runner_backend().is_deep_gemm()
    )


def is_wint4afp8_or_wint4a16_config(
    quant_config: Optional[QuantizationConfig],
) -> bool:
    if quant_config is None:
        return False
    if quant_config.get_name() == "w4afp8":
        return True

    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    if not isinstance(quant_config, CompressedTensorsConfig):
        return False
    linear_scheme = quant_config.target_scheme_map.get("Linear", {})
    weight_quant = linear_scheme.get("weights")
    input_quant = linear_scheme.get("input_activations")
    return quant_config._is_wint4afp8(
        weight_quant, input_quant
    ) or quant_config._is_wint4abf16(weight_quant, input_quant)


# Formats whose qweight / qzeros / scales put the output dim last
# (AutoRound packs as auto_gptq or auto_awq).
_OUTPUTS_LAST_PACKED_FORMATS = (
    "awq",
    "awq_marlin",
    "moe_wna16",
    "gptq",
    "gptq_marlin",
    "auto-round",
)


def fuse_qkv_a_proj_tensors(
    name: str,
    *,
    q_a: torch.Tensor,
    kv_a: torch.Tensor,
    quant_config: Optional[QuantizationConfig] = None,
) -> torch.Tensor:
    """Merge a q_a_proj tensor with its kv_a_proj_with_mqa twin for
    fused_qkv_a_proj_with_mqa; ``weight_shape`` adds the output rows."""
    if q_a.dim() == 0 and kv_a.dim() == 0:
        return q_a
    if name.endswith(".weight_shape"):
        assert q_a.shape == kv_a.shape == (2,) and q_a[1] == kv_a[1], (
            f"{name}: q_a_proj {q_a.tolist()} and kv_a_proj_with_mqa "
            f"{kv_a.tolist()} must share the input size"
        )
        return torch.stack([q_a[0] + kv_a[0], q_a[1]])
    if name.endswith((".weight_g_idx", ".g_idx")):
        if not torch.equal(q_a, kv_a):
            raise ValueError(
                f"{name}: q_a_proj and kv_a_proj_with_mqa use different "
                "activation orders and cannot be fused."
            )
        return q_a
    # AWQ/GPTQ-packed tensors store the output dim last; a projection such a
    # checkpoint leaves unconverted keeps a plain [out, in] weight. Keyed on
    # the format too, since GGUF also names its tensors qweight.
    packed_outputs_last = (
        quant_config is not None
        and quant_config.get_name() in (_OUTPUTS_LAST_PACKED_FORMATS)
        and name.endswith((".qweight", ".qzeros", ".scales"))
    )
    return torch.cat([q_a, kv_a], dim=1 if packed_outputs_last else 0)


def quant_blocks_shared_experts_fusion(
    quant_config: Optional[QuantizationConfig],
) -> bool:
    """Whether the quantization keeps shared experts at a higher precision than
    the routed experts, which would require shared expert fusion to be disabled.
    """
    can_fuse_fn = getattr(quant_config, "can_fuse_shared_expert", None)
    return can_fuse_fn is not None and not can_fuse_fn()


def _get_llama_4_scaling(
    original_max_position_embeddings: int, scaling_beta: float, positions: torch.Tensor
) -> torch.Tensor:
    scaling = 1 + scaling_beta * torch.log(
        1 + torch.floor(positions / original_max_position_embeddings)
    )
    return scaling[..., None, None]


def tiny_router_gemm_max_tokens(
    *, num_experts: int, hidden_size: int, weight_dtype: torch.dtype
) -> int:
    """Rows up to which the tiny GEMM beats cuBLAS for the router, -1 when the
    shape or the device rules it out."""
    if not _is_cuda or _device_sm < 90 or weight_dtype != torch.bfloat16:
        return -1

    from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm

    if not can_use_tiny_gemm(num_experts, hidden_size):
        return -1
    return 16


def dequantize_gptq_int4(
    *,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    zeros_stored_minus_one: bool,
) -> torch.Tensor:
    """Unpack a raw GPTQ int4 linear to a dense [K, N] weight in ``scales.dtype``.

    Layouts: qweight [K // 8, N] int32 (eight 4-bit codes packed along K, low nibble
    first), qzeros [K // group_size, N // 8] int32 (packed along N), scales
    [K // group_size, N]. GPTQ v1 checkpoints store each zero point minus one.
    """
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    codes = ((qweight.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(
        -1, qweight.shape[1]
    )
    zeros = ((qzeros.unsqueeze(-1) >> shifts.view(1, 1, 8)) & 0xF).reshape(
        qzeros.shape[0], -1
    )
    if zeros_stored_minus_one:
        zeros = zeros + 1
    weight = (
        codes.to(torch.float32) - zeros.repeat_interleave(group_size, 0)
    ) * scales.to(torch.float32).repeat_interleave(group_size, 0)
    return weight.to(scales.dtype)
