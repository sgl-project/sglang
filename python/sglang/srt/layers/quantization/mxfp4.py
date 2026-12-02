# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/mxfp4.py

from __future__ import annotations

import os
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING, List, Optional

import torch
from torch.nn.parameter import Parameter

# Silence the TRT-LLM cutlass autotune trace embedded inside FlashInfer's
# cutlass_fused_moe. Its C++ logger reads TLLM_LOG_LEVEL on first kernel launch;
# setdefault preserves any explicit user override.
os.environ.setdefault("TLLM_LOG_LEVEL", "INFO")
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.amx_utils import (
    CPUQuantMethod,
    _amx_process_weight_after_loading,
)
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_moe_runner_backend,
    route_dropped_experts_to_local,
)
from sglang.srt.layers.parameter import GroupQuantScaleParameter, ModelWeightParameter
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.compressed_tensors.utils import should_ignore_layer
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import (
    get_exec,
    get_platform,
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_device_capability,
    get_device_sm,
    is_cpu,
    is_flashinfer_available,
    is_gfx95_supported,
    is_hip,
    is_xpu,
    round_up,
    use_intel_amx_backend,
)
from sglang.srt.utils.common import get_bool_env_var
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_sail

# Serialized MXFP4 scales use raw UE8M0 bytes. Keep fresh parameters valid for
# post-load transforms and dummy initialization; 127 is the neutral scale (1.0).
_UE8M0_ONE = 127


@lru_cache(maxsize=1)
def _is_sm107_supported() -> bool:
    return get_device_capability() == (10, 7)


def _prepare_flashinfer_mxfp8_activations(
    x: torch.Tensor, hidden_size: int
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    prepared = None
    if x.shape[-1] == hidden_size:
        if x.dim() > 2:
            x = x.view(-1, x.shape[-1])
        # K3's routing dispatch may already have quantized these rows and
        # packed the topk ids. Other models use FlashInfer's own activation
        # preparation so the producer matches the fused-MoE input contract.
        from sglang.srt.layers.moe import route_quant_handoff

        prepared = route_quant_handoff.take(x)

    if prepared is not None:
        prepared_packed_topk, x_quant, x_scale = prepared
        x_scale = x_scale.view(torch.float8_e4m3fn)
    # FlashInfer handles SM107 inputs unless K3 reaches this fallback with an
    # exact-width FP32 tensor, which its quantizer rejects. Use SGLang's compatible
    # MXFP8/UE8M0 quantizer for that case; padded inputs still need alignment.
    elif x.shape[-1] != hidden_size or (
        _is_sm107_supported() and x.dtype != torch.float32
    ):
        from sglang.srt.layers.quantization.fp8_utils import (
            flashinfer_mxfp8_quantize,
        )

        prepared_packed_topk = None
        x_quant, x_scale = flashinfer_mxfp8_quantize(x, False, alignment=hidden_size)
        x_scale = x_scale.view(torch.float8_e4m3fn).reshape(*x.shape[:-1], -1)
    else:
        from sglang.kernels.ops.quantization.per_token_group_quant import (
            per_token_group_quant,
        )

        prepared_packed_topk = None
        x_quant, x_scale = per_token_group_quant(x, group_size=32, scale_ue8m0=True)
        x_scale = x_scale.view(torch.float8_e4m3fn)

    return x, prepared_packed_topk, x_quant, x_scale


if is_flashinfer_available():
    from flashinfer import (
        nvfp4_block_scale_interleave,
    )
    from flashinfer.fused_moe.core import (
        get_w2_permute_indices_with_cache,
    )

    # SM90 mixed-input helpers landed in FlashInfer #3084 (post-0.6.10). Older
    # versions don't ship them; gate at import so unrelated code paths still load.
    try:
        from flashinfer.fused_moe import (
            interleave_moe_scales_for_sm90_mixed_gemm,
            interleave_moe_weights_for_sm90_mixed_gemm,
        )

        _FI_HAS_SM90_CUTLASS_MXFP4 = True
    except ImportError:
        interleave_moe_scales_for_sm90_mixed_gemm = None
        interleave_moe_weights_for_sm90_mixed_gemm = None
        _FI_HAS_SM90_CUTLASS_MXFP4 = False
else:
    _FI_HAS_SM90_CUTLASS_MXFP4 = False

_flashinfer_mxfp4_permute_indices_cache: dict[torch.Size, torch.Tensor] = {}
_flashinfer_mxfp4_permute_indices_device_cache: dict[
    tuple[tuple[int, ...], int, int, str, int], torch.Tensor
] = {}


def _aiter_situ_uses_gu_interleaved_weights() -> bool:
    """Match AITER's SiTU activation-mode precedence when choosing weight layout."""
    a8w4 = get_bool_env_var("AITER_SITUV2_A8W4", "false")
    a4w4 = get_bool_env_var("AITER_SITUV2_A4W4", "false")
    return a8w4 or not a4w4


def _aiter_situ_uses_a8w4() -> bool:
    """Match AITER's SiTU activation-mode precedence: A8W4 wins over A4W4, and
    gfx1250 overrides it with fp4 activations."""
    return is_gfx95_supported() and get_bool_env_var("AITER_SITUV2_A8W4", "false")


def gemm_nt_f4f4bf16_fake(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: Optional[torch.Tensor],  # bias
    D: torch.Tensor,  # out
) -> None:
    return


@register_custom_op(mutates_args=["D"], fake_impl=gemm_nt_f4f4bf16_fake)
def gemm_nt_f4f4bf16(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: Optional[torch.Tensor],  # bias
    D: torch.Tensor,  # out
) -> None:
    deep_gemm_wrapper.gemm_nt_f4f4bf16((A, As), (B, Bs), C, D)


def _get_flashinfer_mxfp4_device_permute_indices(
    x: torch.Tensor,
    epilogue_tile_m: int,
    num_elts_per_sf: Optional[int] = None,
) -> torch.Tensor:
    extra_args = {} if num_elts_per_sf is None else {"num_elts_per_sf": num_elts_per_sf}
    permute_indices = get_w2_permute_indices_with_cache(
        _flashinfer_mxfp4_permute_indices_cache,
        x,
        epilogue_tile_m,
        **extra_args,
    )

    device_index = -1 if x.device.index is None else x.device.index
    num_elts_per_sf_key = -1 if num_elts_per_sf is None else num_elts_per_sf
    cache_key = (
        tuple(x.shape),
        epilogue_tile_m,
        num_elts_per_sf_key,
        x.device.type,
        device_index,
    )
    cached_device_indices = _flashinfer_mxfp4_permute_indices_device_cache.get(
        cache_key
    )
    if cached_device_indices is None:
        cached_device_indices = permute_indices.to(x.device)
        _flashinfer_mxfp4_permute_indices_device_cache[cache_key] = (
            cached_device_indices
        )

    return cached_device_indices


if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.models.utils import WeightsMapper

_is_cpu = is_cpu()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_sail = is_sail()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
_aiter_k3_opt = _use_aiter and get_bool_env_var("SGLANG_AITER_K3_OPT")
_is_shuffle_moe_mxfp4 = is_gfx95_supported()
_is_cpu_amx_available = cpu_has_amx_support()

if _is_hip:
    # import aiter
    try:
        from aiter.ops.shuffle import (
            shuffle_scale,
            shuffle_scale_a16w4,
            shuffle_weight,
            shuffle_weight_a16w4,
        )
        from aiter.ops.triton.quant import dynamic_mxfp4_quant
        from aiter.utility.fp4_utils import e8m0_shuffle
    except ImportError as err:
        dynamic_mxfp4_quant = e8m0_shuffle = err

if is_sail():
    try:
        # necessary call for mxfp4 deepgemm usage
        from deep_gemm import preprocess_mxfp4_scales
    except ImportError as e:
        from sglang.srt.utils import logger

        logger.warning(f"Import deepgemm error for running mxfp4 on PPU! {e}")
    from sglang.srt.layers.quantization.ppu_mxfp4_utils import downcast_to_mxfp4


def _dequant_mxfp4_to_bf16_torch(
    packed: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Eager MXFP4 -> bf16 with the same semantics as the JIT kernel."""
    *lead, packed_k = packed.shape
    k = packed_k * 2
    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed.device,
    )
    bf16_max = torch.finfo(torch.bfloat16).max
    flat_packed = packed.reshape(-1, packed_k)
    flat_scale = scale.reshape(-1, k // 32)
    out = torch.empty(
        (flat_packed.shape[0], k), dtype=torch.bfloat16, device=packed.device
    )
    # Chunk rows so the fp32 intermediate stays small for full expert stacks.
    rows_per_chunk = max(1, (1 << 24) // k)
    for start in range(0, flat_packed.shape[0], rows_per_chunk):
        p = flat_packed[start : start + rows_per_chunk].long()
        s = flat_scale[start : start + rows_per_chunk]
        values = torch.stack((e2m1[p & 0xF], e2m1[p >> 4]), dim=-1).view(
            -1, k // 32, 32
        )
        block_scale = (s.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
        dq = (values * block_scale).clamp(-bf16_max, bf16_max)
        dq = torch.where((s == 0xFF).unsqueeze(-1), float("nan"), dq)
        out[start : start + rows_per_chunk] = dq.view(-1, k).to(torch.bfloat16)
    return out.view(*lead, k)


def _dequant_mxfp4_to_bf16(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """MXFP4 -> bf16 along the last dim for the Triton (bf16) MoE fallback."""
    packed = packed.contiguous()
    scale = scale.contiguous()
    if packed.is_cuda and not _is_hip:
        from sglang.kernels.ops.quantization.mxfp4_dequant import mxfp4_dequant

        return mxfp4_dequant(packed, scale)
    return _dequant_mxfp4_to_bf16_torch(packed, scale)


def _dequant_mxfp4_fake(
    x: torch.Tensor, scale: torch.Tensor, float_dtype: torch.dtype
) -> torch.Tensor:
    return torch.empty(
        (*x.shape[:-1], x.shape[-1] * 2), dtype=float_dtype, device=x.device
    )


@register_custom_op(fake_impl=_dequant_mxfp4_fake)
def dequant_mxfp4(
    x: torch.Tensor, scale: torch.Tensor, float_dtype: torch.dtype
) -> torch.Tensor:
    try:
        from quark.torch.kernel import mx
    except ImportError as err:
        raise ImportError(
            "The package `amd-quark` is required to use "
            "MX-FP4 models. Please install it with `pip install "
            "amd-quark`."
        ) from err

    return mx.dq_mxfp4(x, scale, float_dtype)


class Mxfp4Config(QuantizationConfig):
    supports_kimi_k3_quantized_latent_projections = True

    def __init__(
        self,
        ignored_layers: Optional[list[str]] = None,
        is_checkpoint_mxfp4_serialized: bool = False,
        fp8_channelwise_layers: Optional[list[str]] = None,
        packed_modules_mapping: Optional[dict[str, list[str]]] = None,
        enable_online_linear: bool = False,
    ):
        super().__init__()
        self.is_checkpoint_mxfp4_serialized = is_checkpoint_mxfp4_serialized
        self.ignored_layers = ignored_layers
        self.fp8_channelwise_layers = fp8_channelwise_layers
        self.packed_modules_mapping = packed_modules_mapping or {}
        self.enable_online_linear = enable_online_linear

    @classmethod
    def from_config(cls, config):
        quant_method = cls.get_from_keys(config, ["quant_method"])
        is_checkpoint_mxfp4_serialized = "mxfp4" in quant_method
        ignored_layers = cls.get_from_keys_or(
            config, ["ignore", "ignored_layers", "modules_to_not_convert"], None
        )
        fp8_channelwise_layers = cls.get_from_keys_or(
            config, ["fp8_channelwise_layers"], None
        )
        packed_modules_mapping = cls.get_from_keys_or(
            config, ["packed_modules_mapping"], None
        )

        if _is_hip:
            if not is_gfx95_supported():
                platform = torch.cuda.get_device_properties(0).gcnArchName
                raise ValueError(
                    f"Current platform {platform} not support mxfp4 computation"
                )

        return cls(
            ignored_layers=ignored_layers,
            is_checkpoint_mxfp4_serialized=is_checkpoint_mxfp4_serialized,
            fp8_channelwise_layers=fp8_channelwise_layers,
            packed_modules_mapping=packed_modules_mapping,
        )

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_name(cls) -> str:
        return "mxfp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    def is_static_cfg(self):
        return self.is_checkpoint_mxfp4_serialized

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        if self.ignored_layers:
            self.ignored_layers = hf_to_sglang_mapper.apply_list(self.ignored_layers)
        if self.fp8_channelwise_layers:
            self.fp8_channelwise_layers = hf_to_sglang_mapper.apply_list(
                self.fp8_channelwise_layers
            )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.unquant import (
            UnquantizedFusedMoEMethod,
            UnquantizedLinearMethod,
        )
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config

        # fp8 channelwise
        if self.fp8_channelwise_layers and should_ignore_layer(
            prefix,
            ignore=self.fp8_channelwise_layers,
            fused_mapping=self.packed_modules_mapping,
        ):
            return W8A8Fp8Config(is_checkpoint_fp8_serialized=True).get_quant_method(
                layer, prefix
            )

        if isinstance(layer, LinearBase):
            if self.ignored_layers and is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedLinearMethod()
            elif self.enable_online_linear:
                return Mxfp4OnlineLinearMethod()
            elif _is_hip:
                return UnquantizedLinearMethod()
            # only ppu deepgemm support mxfp4
            elif self.is_checkpoint_mxfp4_serialized and _is_sail:
                return Mxfp4LinearMethod(prefix=prefix)
            else:
                return None
        elif isinstance(layer, FusedMoE):
            if self.ignored_layers and should_ignore_layer(
                prefix,
                ignore=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedFusedMoEMethod()
            if self.is_checkpoint_mxfp4_serialized:
                return Mxfp4MoEMethod(prefix=prefix)
            else:
                return Mxfp4DynamicQuantMoEMethod()
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


class Mxfp4LinearMethod(LinearMethodBase):
    def __init__(
        self,
        prefix: str,
    ):
        self.prefix = prefix

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.get("weight_loader")
        self.logical_widths = output_partition_sizes
        weight_dtype = torch.uint8
        scale_dtype = torch.uint8
        mxfp4_block = 32
        extra_weight_attrs.update({"quant_method": "group"})

        if input_size_per_partition % mxfp4_block != 0:
            raise ValueError(
                f"Weight input_size_per_partition = {input_size_per_partition} is not divisible by {mxfp4_block}."
            )

        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // 2,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // mxfp4_block,
                dtype=scale_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer):
        layer.weight = Parameter(layer.weight.t(), requires_grad=False)

        weight_scale = layer.weight_scale
        processed_scale = preprocess_mxfp4_scales(weight_scale)
        layer.weight_scale = Parameter(processed_scale, requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        if bias is not None:
            bias = bias.to(torch.float32)
        x_q, x_scale = downcast_to_mxfp4(x, axis=1)

        out = torch.empty(
            (x_q.shape[0], layer.weight.t().shape[0]),
            dtype=torch.bfloat16,
            device=x_q.device,
        )
        gemm_nt_f4f4bf16(x_q, x_scale, layer.weight.t(), layer.weight_scale, bias, out)
        return out.to(x.dtype)


class Mxfp4MoEMethod(FusedMoEMethodBase):
    def __init__(
        self,
        prefix: str,
    ):
        super().__init__()

        self.prefix = prefix
        self.topk_indices_dtype = None
        self.with_bias = False
        self.use_flashinfer = get_moe_runner_backend().is_flashinfer_mxfp4()
        self.use_marlin = get_moe_runner_backend().is_marlin()
        # Weight layout, post-load processing and apply() must agree with the
        # runner create_moe_runner() builds: an explicit --moe-runner-backend
        # wins over SGLANG_USE_AITER, which only applies in auto mode.
        if get_moe_runner_backend().is_auto():
            self.use_aiter_moe = _use_aiter and get_moe_a2a_backend().supports_aiter()
        else:
            self.use_aiter_moe = get_moe_runner_backend().is_aiter()
        # True W4A8: DeepGEMM fp8_fp4 grouped GEMM (SM100 MXF8F6F4 UMMA).
        # Weights stay MXFP4 (e2m1 + ue8m0 g32, zero requantization);
        # activations are quantized to fp8 per-token-group-128.
        self.use_deep_gemm = get_moe_runner_backend().is_deep_gemm()
        # MegaMoE calls DeepGEMM directly instead of going through the selected
        # MoE runner, so it needs the same unpadded checkpoint layout and
        # DeepGEMM scale preparation even when the runner is flashinfer_mxfp4.
        self.use_mega_moe = get_moe_a2a_backend().is_megamoe()
        if _is_sail and self.use_mega_moe:
            self.use_deepgemm_mxfp4_w4a16_valu = False
            self.use_deepgemm_mxfp4_w4a16_mma = False
            self.use_deepgemm_mxfp4_w4a8 = False
            w4a8_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.get()
            w4a16_enabled = (
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.get()
                or envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.get()
            )
            if w4a8_enabled and w4a16_enabled:
                raise ValueError("PPU MegaMoE W4A8 and W4A16 are mutually exclusive.")
            self._mega_moe_mma_type = "mxf4xmxf4"
            if w4a8_enabled:
                self._mega_moe_mma_type = "fp8xmxfp4"
            elif w4a16_enabled:
                self._mega_moe_mma_type = "bf16xmxfp4"
        else:
            valu_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.get()
            mma_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.get()
            self._validate_ppu_mxfp4_w4a16(
                valu_enabled,
                mma_enabled,
            )
            self.use_deepgemm_mxfp4_w4a16_valu = (
                _is_sail and self.use_deep_gemm and valu_enabled
            )
            self.use_deepgemm_mxfp4_w4a16_mma = (
                _is_sail and self.use_deep_gemm and mma_enabled
            )
            self.use_deepgemm_mxfp4_w4a8 = (
                _is_sail and envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.get()
            )
            if self.use_deepgemm_mxfp4_w4a8:
                if not self.use_deep_gemm:
                    raise ValueError(
                        "PPU MXFP4 W4A8 requires --moe-runner-backend deep_gemm."
                    )
                if valu_enabled or mma_enabled:
                    raise ValueError("PPU MXFP4 W4A8 and W4A16 are mutually exclusive.")
                moe_a2a_backend = get_moe_a2a_backend()
                if get_device_sm() < 89 or not (
                    moe_a2a_backend.is_none() or moe_a2a_backend.is_deepep()
                ):
                    raise ValueError(
                        "SAIL MXFP4 W4A8 requires SM89+ and none/deepep MoE a2a."
                    )
                if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
                    raise RuntimeError("PPU MXFP4 W4A8 requires DeepGEMM.")
                if moe_a2a_backend.is_deepep():
                    output_dtype = get_exec().moe.deepep_dispatcher_output_dtype
                    if output_dtype == "auto":
                        output_dtype = (
                            "bf16" if envs.SGLANG_DEEPEP_BF16_DISPATCH.get() else "fp8"
                        )
                    if output_dtype != "fp8":
                        raise ValueError(
                            "PPU MXFP4 W4A8 requires FP8 DeepEP dispatch; "
                            f"effective dtype is {output_dtype}. "
                            "Set --deepep-dispatcher-output-dtype fp8."
                        )
        self.flashinfer_mxfp4_moe_precision = (
            get_exec().moe.flashinfer_mxfp4_moe_precision
        )
        self._use_sm90_humming = False
        # When `flashinfer_mxfp4` is enabled, dispatch to one of three FlashInfer
        # entry points depending on the GPU:
        #   - SM100 (Blackwell)  -> trtllm_fp4_block_scale_moe (existing)
        #   - SM120 (Blackwell)  -> cutlass_fused_moe(MXFP8 x MXFP4)
        #   - SM90  (Hopper)     -> cutlass_fused_moe(use_w4_group_scaling=True),
        #                           W4A16 by default (PR #3084) or opt-in
        #                           Humming W4A8 (PR #3738/#4431)
        self._fi_kernel: Optional[str] = None
        if self.use_flashinfer:
            # precision=fp8 is an SM90 knob (Humming W4A8). The Blackwell
            # paths already run MXFP8 activations, so the flag is inert there
            # rather than an error -- one config can move across hardware.
            if get_platform().is_sm100:
                self._fi_kernel = "trtllm_sm100"
            elif get_platform().is_sm120:
                self._fi_kernel = "cutlass_sm120"
            elif get_platform().is_sm90:
                if not _FI_HAS_SM90_CUTLASS_MXFP4:
                    raise RuntimeError(
                        "moe_runner_backend=flashinfer_mxfp4 on SM90 requires the "
                        "interleave_moe_{weights,scales}_for_sm90_mixed_gemm helpers "
                        "from FlashInfer PR #3084 (>= 0.6.11). Upgrade flashinfer-python "
                        "or pick a different backend (e.g. marlin)."
                    )
                self._use_sm90_humming = self.flashinfer_mxfp4_moe_precision == "fp8"
                self._fi_kernel = "cutlass_sm90"
            else:
                raise NotImplementedError(
                    "moe_runner_backend=flashinfer_mxfp4 requires SM90, SM100, "
                    "or SM120."
                )

    @staticmethod
    def is_deepgemm_moe_runner_backend_enabled() -> bool:
        """Check if MoE will actually use DeepGEMM runner for MXFP4."""
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend

        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_deep_gemm():
            assert _is_sail and get_device_sm() >= 89, (
                f"Only ppu sm89 and above support mxfp4 deep_gemm, use other moe backend on current platform please."
            )
            return True
        if moe_runner_backend.is_auto():
            return (
                deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                and (
                    get_moe_a2a_backend().is_deepep()
                    or get_moe_a2a_backend().is_megamoe()
                    or get_moe_a2a_backend().is_mooncake()
                    or envs.SGLANG_SAIL_DEEPGEMM_MOE.get()
                )
                and _is_sail
                and get_device_sm() >= 89
            )
        return False

    @staticmethod
    def _validate_ppu_mxfp4_w4a16(
        valu_enabled: bool,
        mma_enabled: bool,
    ) -> None:
        if not _is_sail:
            return
        if valu_enabled and mma_enabled:
            raise ValueError(
                "SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16 and "
                "SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA are mutually exclusive."
            )
        if not (valu_enabled or mma_enabled):
            return
        if mma_enabled and get_device_sm() < 89:
            raise ValueError("PPU MXFP4 W4A16 MMA requires SM89 or newer.")

        selector = (
            "SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA"
            if mma_enabled
            else "SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16"
        )
        moe_runner_backend = get_moe_runner_backend()
        if not moe_runner_backend.is_deep_gemm():
            raise ValueError(
                f"{selector}=1 requires "
                "--moe-runner-backend deep_gemm; only DeepGEMM "
                "supports PPU MXFP4 W4A16."
            )
        moe_a2a_backend = get_moe_a2a_backend()
        if not (moe_a2a_backend.is_none() or moe_a2a_backend.is_deepep()):
            raise ValueError(
                f"{selector}=1 only supports --moe-a2a-backend none or deepep."
            )
        if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            raise RuntimeError(
                "PPU MXFP4 DeepGEMM is not available. This usually means the "
                "deep_gemm package is not installed or has been disabled via "
                "SGLANG_ENABLE_JIT_DEEPGEMM=0."
            )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        self.num_experts = num_experts
        weight_dtype = torch.uint8
        scale_dtype = torch.uint8
        self.with_bias = with_bias
        if _is_sail and self.use_mega_moe:
            layer._mega_moe_mma_type = self._mega_moe_mma_type
        use_ppu_w4a16_valu = self.use_deepgemm_mxfp4_w4a16_valu
        use_ppu_w4a16_mma = self.use_deepgemm_mxfp4_w4a16_mma
        use_ppu_w4a16 = use_ppu_w4a16_valu or use_ppu_w4a16_mma
        if getattr(self, "use_deepgemm_mxfp4_w4a8", False) and with_bias:
            raise ValueError("PPU MXFP4 W4A8 does not support expert bias.")
        if getattr(self, "use_deepgemm_mxfp4_w4a8", False):
            config = layer.moe_runner_config
            if config.activation not in ("silu", "situ") or not config.is_gated:
                raise ValueError("SAIL MXFP4 W4A8 requires gated SiLU or SiTU experts.")
            if config.silu_mul_keep_fp32 or (
                config.activation == "silu"
                and (
                    config.gemm1_alpha is not None
                    or config.gemm1_clamp_limit is not None
                )
            ):
                raise ValueError(
                    "SAIL MXFP4 W4A8 does not support this activation configuration."
                )
            if hidden_size % 128 or intermediate_size_per_partition % 64:
                raise ValueError(
                    "SAIL MXFP4 W4A8 requires H % 128 == 0 and I % 64 == 0."
                )
        if use_ppu_w4a16_mma and with_bias:
            raise ValueError("PPU MXFP4 W4A16 MMA does not support expert bias.")
        mxfp4_block = 32
        # The bf16-dequant fallback (Triton runner) pads the intermediate to 64,
        # which also covers gpt_oss.py's whole-block intermediate sharding.
        dequant_padding_alignment = 64
        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.GROUP.value}
        )

        # pad the intermediate size to be a multiple of 2 * mxfp4_block
        # for to hold non-uniform sharded tensor as well as swizzling
        intermediate_size_per_partition_after_pad = intermediate_size_per_partition
        if (self.use_marlin and not self.use_mega_moe) or (use_ppu_w4a16_valu):
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, 128
            )
            hidden_size = round_up(hidden_size, 256)
            self.hidden_pad = hidden_size - layer.hidden_size
            self.intermediate_pad = (
                intermediate_size_per_partition_after_pad
                - layer.intermediate_size_per_partition
            )
        elif use_ppu_w4a16_mma:
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, 64
            )
            hidden_size = round_up(hidden_size, 64)
            self.hidden_pad = hidden_size - layer.hidden_size
            self.intermediate_pad = (
                intermediate_size_per_partition_after_pad
                - layer.intermediate_size_per_partition
            )
        elif self.use_deep_gemm or self.use_mega_moe:
            # DeepGEMM fp8_fp4 grouped GEMM consumes the checkpoint layout
            # directly (packed e2m1 K-major + ue8m0 g32 scales); no padding.
            pass
        elif get_platform().is_sm100:
            if self.use_flashinfer:
                # FlashInfer trtllm-gen FP4 kernel actual alignment:
                # intermediate: scale shuffle needs M%128==0 → intermediate%64==0
                # hidden: finalize kernel needs K%32==0, block quant needs K%32==0
                # Using 128 alignment (not 256) since 256 was overly conservative
                # and causes 60GB/GPU waste for models like K3 (384 intermediate).
                intermediate_size_per_partition_after_pad = round_up(
                    intermediate_size_per_partition, 128
                )
                hidden_size = round_up(hidden_size, 128)
            else:
                intermediate_size_per_partition_after_pad = round_up(
                    intermediate_size_per_partition, dequant_padding_alignment
                )
        elif self._fi_kernel in ("cutlass_sm90", "cutlass_sm120"):
            # CUTLASS mixed-input GEMM dimensions must be % 128 == 0. The
            # kernels also expect ``fc1_expert_weights`` in halved
            # ``[up; gate]`` layout, which means the padding boundary must
            # fall on the gate / up split.
            #
            # The mxfp4 weight loader (FusedMoE.weight_loader fast path) does
            # a NAIVE copy of HF's ``[2*intermediate_size, hidden_packed]``
            # tensor into the buffer's ``[:dim1, :dim2]`` slice. Padding the
            # buffer here would push the gate/up boundary, so HF's "up"
            # rows would land in the buffer's "gate" half and vice versa.
            # Marlin sidesteps this by not padding; we do the same and
            # rebuild a properly-padded buffer in the architecture-specific
            # CUTLASS post-load processor after the load completes.
            self._padded_intermediate = round_up(intermediate_size_per_partition, 128)
            self._padded_hidden = round_up(hidden_size, 128)
            # `hidden_size` here may ALREADY be FusedMoE's rounded value (GPT-OSS
            # 2880 -> 3072). Remember the checkpoint's K so the post-load
            # processor can exclude the never-written tail from Humming's
            # per-expert scale range.
            self._unpadded_hidden = getattr(layer, "hidden_size_unpadded", hidden_size)
            # create_weights below uses the *unpadded* sizes so the loader's
            # naive-copy fast path is correct.
            intermediate_size_per_partition_after_pad = intermediate_size_per_partition
        elif self.use_aiter_moe:
            # Expert intermediate is padded to 128 or 256. On K3 (TP8) the 256
            # default costs +33% mem (3072/8=384 -> 512). K3 FlyDSL MoE works with
            # 128 padding, so relaxing to 128 saves that memory and lets the TP8
            # decode CUDA graph range grow from 20 to 120.
            _inter_align = 128 if _aiter_k3_opt else 256
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, _inter_align
            )

            hidden_size = round_up(hidden_size, 256)
            self.hidden_pad = hidden_size - layer.hidden_size
            self.intermediate_pad = (
                intermediate_size_per_partition_after_pad
                - layer.intermediate_size_per_partition
            )
        elif _is_xpu:
            # The XPU grouped GEMM recovers K/N from the packed weight shapes and
            # the group size from the scale shape, so it takes the checkpoint
            # dims. Keep this ahead of the bf16-dequant branch so the XPU layout
            # is not padded to its alignment.
            #
            # Align to mxfp4_block anyway: gpt_oss.py shards the intermediate by
            # whole mxfp4 blocks (ceil(blocks / tp) * 32), so a rank's slice can
            # exceed intermediate_size / tp -- 736 vs 720 for gpt-oss-20b at
            # tp=4, which overflows an unaligned buffer during load. round_up to
            # 32 reproduces the loader's shard exactly, so no rows are wasted and
            # the kernel still sees the true dims.
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, mxfp4_block
            )
        elif not _is_cpu:
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, dequant_padding_alignment
            )

        self.intermediate_size_per_partition = intermediate_size_per_partition_after_pad

        self.hidden_size = hidden_size
        # Fused gate_up_proj (column parallel)
        w13_weight = torch.nn.Parameter(
            torch.zeros(
                layer.num_local_experts,
                2 * intermediate_size_per_partition_after_pad,
                hidden_size // 2,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.full(
                (
                    layer.num_local_experts,
                    2 * intermediate_size_per_partition_after_pad,
                    hidden_size // mxfp4_block,
                ),
                fill_value=_UE8M0_ONE,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        w13_weight_scale.quant_method = "group"

        create_bias = (with_bias or not _is_hip) and not use_ppu_w4a16_mma
        if create_bias or not (
            use_ppu_w4a16 or self.is_deepgemm_moe_runner_backend_enabled()
        ):
            w13_weight_bias = torch.nn.Parameter(
                torch.zeros(
                    layer.num_local_experts,
                    2 * intermediate_size_per_partition_after_pad,
                    dtype=torch.bfloat16,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_bias", w13_weight_bias)
            set_weight_attrs(w13_weight_bias, extra_weight_attrs)

        # down_proj (row parallel)
        w2_weight = torch.nn.Parameter(
            torch.zeros(
                layer.num_local_experts,
                hidden_size,
                intermediate_size_per_partition_after_pad // 2,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w2_weight_scale = torch.nn.Parameter(
            torch.full(
                (
                    layer.num_local_experts,
                    hidden_size,
                    intermediate_size_per_partition_after_pad // mxfp4_block,
                ),
                fill_value=_UE8M0_ONE,
                dtype=scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)
        w2_weight_scale.quant_method = "group"

        if create_bias or not (
            use_ppu_w4a16 or self.is_deepgemm_moe_runner_backend_enabled()
        ):
            w2_weight_bias = torch.nn.Parameter(
                torch.zeros(layer.num_local_experts, hidden_size, dtype=torch.bfloat16),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_bias", w2_weight_bias)
            set_weight_attrs(w2_weight_bias, extra_weight_attrs)

    def process_weights_after_loading(self, layer):
        if get_moe_a2a_backend().is_mori() and hasattr(layer, "dispatcher"):
            # Resolve MORI dtype overrides and build the EPv2 op before KV cache
            # sizing. No weight_dtype keeps bf16 dispatch, the validated default here.
            layer.dispatcher.set_quant_config({})

        if getattr(self, "use_deepgemm_mxfp4_w4a8", False):
            from deep_gemm import PreprocessMode, preprocess_weights_and_scales

            down_k = layer.w2_weight.shape[-1] * 2
            down_k_pad = round_up(down_k, 128) - down_k
            if down_k_pad:
                layer.w2_weight.data = torch.nn.functional.pad(
                    layer.w2_weight.data, (0, down_k_pad // 2)
                )
                layer.w2_weight_scale.data = torch.nn.functional.pad(
                    layer.w2_weight_scale.data,
                    (0, down_k_pad // 32),
                    value=_UE8M0_ONE,
                )

            for weight_name in ("w13_weight", "w2_weight"):
                scale_name = f"{weight_name}_scale"
                weight, scale, inv_scale = preprocess_weights_and_scales(
                    PreprocessMode.W4A8_MXFP4_MMA,
                    False,
                    getattr(layer, weight_name).data,
                    getattr(layer, scale_name).data,
                )
                getattr(layer, weight_name).data = weight
                getattr(layer, scale_name).data = scale
                setattr(layer, f"{weight_name}_inv_scale", inv_scale)
            torch.cuda.empty_cache()
            return

        if _is_sail and self.use_deepgemm_mxfp4_w4a16_mma:
            from sglang.srt.layers.quantization.ppu_mxfp4_utils import (
                preprocess_mxfp4_w4a16_mma_scales,
            )

            for weight_name in ("w13_weight", "w2_weight"):
                weight = getattr(layer, weight_name)
                if weight.dtype != torch.uint8 or weight.ndim != 3:
                    raise ValueError(
                        "PPU MXFP4 W4A16 MMA requires direct uint8 weights, "
                        f"got {weight_name} with dtype={weight.dtype}, "
                        f"shape={tuple(weight.shape)}."
                    )
            for scale_name in ("w13_weight_scale", "w2_weight_scale"):
                scale = getattr(layer, scale_name)
                setattr(
                    layer,
                    scale_name,
                    Parameter(
                        preprocess_mxfp4_w4a16_mma_scales(scale),
                        requires_grad=False,
                    ),
                )
            del scale, weight
            torch.cuda.empty_cache()
            return

        if (self.use_marlin and not self.use_mega_moe) or (
            _is_sail and self.use_deepgemm_mxfp4_w4a16_valu
        ):
            from sglang.srt.layers.quantization.marlin_utils import (
                check_moe_marlin_supports_layer,
            )
            from sglang.srt.layers.quantization.marlin_utils_fp4 import (
                deinterleave_moe_mxfp4_w13_for_marlin,
                prepare_moe_mxfp4_layer_for_marlin,
            )

            if self.use_marlin and (
                not get_platform().is_sm90
                and not get_platform().is_sm100
                and not get_platform().is_sm120
            ):
                raise RuntimeError("MXFP4 Marlin requires SM90+.")
            if not check_moe_marlin_supports_layer(layer, 32, allow_tile_padding=True):
                raise RuntimeError(
                    "Current MXFP4 MoE layer is not supported by Marlin."
                )

            if self.moe_runner_config.gemm1_alpha is not None and getattr(
                self.moe_runner_config, "gate_up_interleaved", True
            ):
                deinterleave_moe_mxfp4_w13_for_marlin(layer)
            prepare_moe_mxfp4_layer_for_marlin(layer)
            if _is_sail and self.use_deepgemm_mxfp4_w4a16_valu:
                # DeepGEMM uses uint8 E8M0 scales to select its MXFP4/E2M1 path.
                for scale_name in ("w13_weight_scale", "w2_weight_scale"):
                    scale = getattr(layer, scale_name)
                    setattr(
                        layer,
                        scale_name,
                        Parameter(scale.view(torch.uint8), requires_grad=False),
                    )
                del scale
                # Release stale loader tensors and Marlin conversion buffers
                # before KV-cache sizing measures available device memory.
                torch.cuda.empty_cache()
            layer._mxfp4_backend = "marlin"
            return

        if self.use_deep_gemm or self.use_mega_moe:
            # PPU DeepGEMM MoE uses FP4xFP4 (f4f4) with preprocess_mxfp4_scales.
            # The SM100 path below assumes FP8 activations + FP4 weights via
            # recipe=(1,32) and f8f8 APIs that accept logical-K recipes; PPU's
            # nopad f8f8 kernel compares physical K and asserts
            # m/k/n mismatch (weight K is packed K/2).
            if _is_sail:
                if self.use_mega_moe:
                    if getattr(layer, "_mega_moe_weights_built", False):
                        return
                    if self.with_bias:
                        raise ValueError("PPU MegaMoE does not support expert bias")
                    import deep_gemm

                    mma_type = self._mega_moe_mma_type
                    transform = deep_gemm.transform_weights_for_mega_moe
                    if mma_type == "fp8xmxfp4":
                        transform = deep_gemm.transform_weights_for_w4a8_mega_moe
                    elif mma_type == "bf16xmxfp4":
                        transform = deep_gemm.transform_weights_for_w4a16_mega_moe

                    # PPU MegaMoE consumes raw uint8 scales, before preprocessing.
                    l1_pair, l2_pair = transform(
                        (
                            layer.w13_weight.data,
                            torch.stack(list(layer.w13_weight_scale)),
                        ),
                        (
                            layer.w2_weight.data,
                            torch.stack(list(layer.w2_weight_scale)),
                        ),
                    )
                    layer.mega_l1_weights = l1_pair
                    layer.mega_l2_weights = l2_pair
                    layer.w13_weight.data = l1_pair[0]
                    layer.w13_weight_scale.data = l1_pair[1]
                    layer.w2_weight.data = l2_pair[0]
                    layer.w2_weight_scale.data = l2_pair[1]
                    layer._mega_moe_mma_type = mma_type
                    layer._mega_moe_weights_built = True
                    layer._mxfp4_backend = "deep_gemm"
                    torch.cuda.empty_cache()
                    return
                if self.with_bias:
                    w13_weight_bias = layer.w13_weight_bias.to(torch.float32)
                    w2_weight_bias = layer.w2_weight_bias.to(torch.float32)
                    layer.w13_weight_bias = Parameter(
                        w13_weight_bias, requires_grad=False
                    )
                    layer.w2_weight_bias = Parameter(
                        w2_weight_bias, requires_grad=False
                    )
                w13_scale = preprocess_mxfp4_scales(
                    torch.stack(list(layer.w13_weight_scale), dim=0)
                )
                layer.w13_weight_scale = Parameter(w13_scale, requires_grad=False)
                w2_scale = preprocess_mxfp4_scales(
                    torch.stack(list(layer.w2_weight_scale), dim=0)
                )
                layer.w2_weight_scale = Parameter(w2_scale, requires_grad=False)
                layer._mxfp4_backend = "deep_gemm"
                torch.cuda.empty_cache()
                return

            from deep_gemm import transform_sf_into_required_layout

            # Packed fp4 (e2m1 x2 per byte) weights: DeepGEMM expects int8.
            layer.w13_weight.data = layer.w13_weight.data.view(torch.int8)
            layer.w2_weight.data = layer.w2_weight.data.view(torch.int8)
            # Checkpoint scales are uint8 e8m0 (biased exponents). DeepGEMM
            # SM100 needs them in packed-UE8M0 TMA-aligned MN-major layout.
            # Round-trip through fp32 is exact (values are powers of two).
            for scale_name, weight in (
                ("w13_weight_scale", layer.w13_weight),
                ("w2_weight_scale", layer.w2_weight),
            ):
                scale = getattr(layer, scale_name)
                num_experts, n, _ = scale.data.shape
                k = weight.shape[2] * 2
                scale_f32 = scale.data.view(torch.float8_e8m0fnu).to(torch.float32)
                scale.data = transform_sf_into_required_layout(
                    scale_f32,
                    mn=n,
                    k=k,
                    recipe=(1, 32),
                    num_groups=num_experts,
                    disable_ue8m0_cast=False,
                )
            if self.use_mega_moe:
                # MegaMoE consumes the same transformed sf, plus its own
                # interleaved/UTCCP weight layout. K3 routes EVERY batch
                # through mega (the megamoe backend has no a2a fallback), so
                # the contig-layout originals are dead weight — repoint the
                # params at the mega tensors to reclaim ~1.9GB/layer/rank
                # (keeping both layouts OOMs: 92 layers double the experts).
                from deep_gemm import transform_weights_for_mega_moe

                from sglang.srt.layers.moe.mega_moe import (
                    _mega_moe_mma_type,
                    check_mega_moe_shapes,
                )

                mma_type = _mega_moe_mma_type(layer)
                check_mega_moe_shapes(
                    hidden=layer.w13_weight.shape[2] * 2,
                    intermediate=layer.w13_weight.shape[1] // 2,
                    mma_type=mma_type,
                )
                l1_pair, l2_pair = transform_weights_for_mega_moe(
                    (layer.w13_weight.data, layer.w13_weight_scale.data),
                    (layer.w2_weight.data, layer.w2_weight_scale.data),
                    mma_type=mma_type,
                )
                layer.mega_l1_weights = l1_pair
                layer.mega_l2_weights = l2_pair
                layer.w13_weight.data = l1_pair[0]
                layer.w13_weight_scale.data = l1_pair[1]
                layer.w2_weight.data = l2_pair[0]
                layer.w2_weight_scale.data = l2_pair[1]
                layer._mega_moe_weights_built = True
            layer._mxfp4_backend = "deep_gemm"
            return

        if self._fi_kernel == "cutlass_sm90":
            self._process_weights_for_sm90_cutlass(layer)
            return
        if self._fi_kernel == "cutlass_sm120":
            self._process_weights_for_sm120_cutlass(layer)
            return
        if self.use_flashinfer:
            # Per-expert buffers are local (create_weights uses num_local_experts);
            # the global self.num_experts here breaks EP>1. Mirrors the SM90 path.
            E = layer.num_local_experts
            _alpha = getattr(layer.moe_runner_config, "gemm1_alpha", None) or 1.702
            _limit = getattr(layer.moe_runner_config, "gemm1_clamp_limit", None) or 7.0
            layer.gemm1_alpha = Parameter(
                torch.tensor([_alpha] * E, dtype=torch.float32).cuda(),
                requires_grad=False,
            )
            layer.gemm1_beta = Parameter(
                torch.tensor([1.0] * E, dtype=torch.float32).cuda(),
                requires_grad=False,
            )
            layer.gemm1_clamp_limit = Parameter(
                torch.tensor([_limit] * E, dtype=torch.float32).cuda(),
                requires_grad=False,
            )
            layer._situ_routing_bias_bf16 = None
            sf_block_size = 32  # mxfp4 block size

            assert (
                layer.w13_weight.dim() == 3
                and layer.w13_weight.shape[0] == E
                and layer.w13_weight.shape[1]
                == self.intermediate_size_per_partition * 2
                and layer.w13_weight.shape[2] == self.hidden_size // 2
            )
            assert (
                layer.w13_weight_scale.dim() == 3
                and layer.w13_weight_scale.shape[0] == E
                and layer.w13_weight_scale.shape[1]
                == self.intermediate_size_per_partition * 2
                and layer.w13_weight_scale.shape[2] == self.hidden_size // sf_block_size
            )
            assert (
                layer.w2_weight.dim() == 3
                and layer.w2_weight.shape[0] == E
                and layer.w2_weight.shape[1] == self.hidden_size
                and layer.w2_weight.shape[2]
                == self.intermediate_size_per_partition // 2
            )
            assert (
                layer.w2_weight_scale.dim() == 3
                and layer.w2_weight_scale.shape[1] == self.hidden_size
                and layer.w2_weight_scale.shape[2]
                == self.intermediate_size_per_partition // sf_block_size
            )
            assert (
                layer.w13_weight_bias.dim() == 2
                and layer.w13_weight_bias.shape[0] == E
                and layer.w13_weight_bias.shape[1]
                == self.intermediate_size_per_partition * 2
            )
            assert (
                layer.w2_weight_bias.dim() == 2
                and layer.w2_weight_bias.shape[0] == E
                and layer.w2_weight_bias.shape[1] == self.hidden_size
            )

            w13_weight_scale = layer.w13_weight_scale.data
            w2_weight_scale = layer.w2_weight_scale.data
            w13_weight = layer.w13_weight.data
            w2_weight = layer.w2_weight.data
            w13_bias = layer.w13_weight_bias.data.to(torch.float32)
            w2_bias = layer.w2_weight_bias.data.to(torch.float32)

            # Swap w1 and w3 as the definition of
            # swiglu is different in the trtllm-gen
            def swap_every_two_rows(x, axis=-1):
                shape = x.shape
                if axis < 0:
                    axis = len(shape) + axis

                # Create a new shape with pairs swapped along specified axis
                new_shape = list(shape)
                new_shape[axis] = shape[axis] // 2
                new_shape.insert(axis + 1, 2)

                # Reshape to expose pairs, swap them, and reshape back
                x = x.reshape(*new_shape)
                x = x.flip(axis + 1)
                new_shape = list(shape)
                return x.reshape(*new_shape)

            if getattr(layer.moe_runner_config, "gate_up_interleaved", True):
                w13_weight_scale = swap_every_two_rows(w13_weight_scale, -2)
                w13_weight = swap_every_two_rows(w13_weight, -2)
                w13_bias = swap_every_two_rows(w13_bias, -1)
            else:
                # Non-interleaved layout (e.g. K3 Latent MoE): first half = gate
                # (w1), second half = up (w3). The trtllm-gen fused gated-act
                # epilogue wants rows interleaved as (up_i, gate_i) PAIRS -
                # the layout get_reorder_rows_for_gated_act_gemm_row_indices
                # produces from [linear; gate] halves, and what the
                # interleaved branch above arrives at via swap_every_two_rows.
                # A plain halves swap keeps rows blocked and pairs up_i with
                # up_{i+1}, which scrambles the gated activation.
                half = w13_weight.shape[-2] // 2
                pair_idx = torch.empty(2 * half, dtype=torch.long)
                pair_idx[0::2] = torch.arange(half) + half  # up (w3)
                pair_idx[1::2] = torch.arange(half)  # gate (w1)
                w13_weight = w13_weight[..., pair_idx, :].contiguous()
                w13_weight_scale = w13_weight_scale[..., pair_idx, :].contiguous()
                w13_bias = w13_bias[..., pair_idx].contiguous()

            # Shuffle weights and scaling factors for transposed mma output
            gemm1_weights_mxfp4_shuffled = []
            gemm1_scales_mxfp4_shuffled = []
            gemm2_weights_mxfp4_shuffled = []
            gemm2_scales_mxfp4_shuffled = []
            gemm1_bias_shuffled = []
            gemm2_bias_shuffled = []
            epilogue_tile_m = 128  # FIXME: this depends on the kernel internals
            w13_weight_permute_indices = _get_flashinfer_mxfp4_device_permute_indices(
                w13_weight[0].view(torch.uint8),
                epilogue_tile_m,
            )
            w13_scale_permute_indices = _get_flashinfer_mxfp4_device_permute_indices(
                w13_weight_scale[0].view(torch.uint8),
                epilogue_tile_m,
                num_elts_per_sf=16,
            )
            w13_bias_permute_indices = _get_flashinfer_mxfp4_device_permute_indices(
                w13_bias[0].reshape(-1, 1),
                epilogue_tile_m,
            )

            w2_weight_permute_indices = _get_flashinfer_mxfp4_device_permute_indices(
                w2_weight[0].view(torch.uint8),
                epilogue_tile_m,
            )
            w2_scale_permute_indices = _get_flashinfer_mxfp4_device_permute_indices(
                w2_weight_scale[0].view(torch.uint8),
                epilogue_tile_m,
                num_elts_per_sf=16,
            )
            w2_bias_permute_indices = _get_flashinfer_mxfp4_device_permute_indices(
                w2_bias[0].reshape(-1, 1),
                epilogue_tile_m,
            )

            for i in range(E):
                gemm1_weights_mxfp4_shuffled.append(
                    w13_weight[i]
                    .view(torch.uint8)[w13_weight_permute_indices]
                    .contiguous()
                )

                gemm1_scales_mxfp4_shuffled.append(
                    nvfp4_block_scale_interleave(
                        w13_weight_scale[i]
                        .view(torch.uint8)[w13_scale_permute_indices]
                        .contiguous()
                    )
                )

                gemm1_bias_shuffled.append(
                    w13_bias[i].reshape(-1, 1)[w13_bias_permute_indices].contiguous()
                )

                gemm2_weights_mxfp4_shuffled.append(
                    w2_weight[i]
                    .view(torch.uint8)[w2_weight_permute_indices]
                    .contiguous()
                )

                gemm2_scales_mxfp4_shuffled.append(
                    nvfp4_block_scale_interleave(
                        w2_weight_scale[i]
                        .view(torch.uint8)[w2_scale_permute_indices]
                        .contiguous()
                    )
                )

                gemm2_bias_shuffled.append(
                    w2_bias[i].reshape(-1, 1)[w2_bias_permute_indices].contiguous()
                )

            w13_weight = torch.stack(gemm1_weights_mxfp4_shuffled)
            w13_weight_scale = (
                torch.stack(gemm1_scales_mxfp4_shuffled)
                .reshape(
                    E,
                    2 * self.intermediate_size_per_partition,
                    self.hidden_size // sf_block_size,
                )
                .view(torch.float8_e4m3fn)
            )

            w2_weight = torch.stack(gemm2_weights_mxfp4_shuffled)
            w2_weight_scale = (
                torch.stack(gemm2_scales_mxfp4_shuffled)
                .reshape(
                    E,
                    self.hidden_size,
                    self.intermediate_size_per_partition // sf_block_size,
                )
                .view(torch.float8_e4m3fn)
            )

            layer.w13_weight = Parameter(w13_weight, requires_grad=False)
            layer.w13_weight_scale = Parameter(w13_weight_scale, requires_grad=False)
            layer.w2_weight = Parameter(w2_weight, requires_grad=False)
            layer.w2_weight_scale = Parameter(w2_weight_scale, requires_grad=False)
            layer.w13_weight_bias = Parameter(
                torch.stack(gemm1_bias_shuffled).reshape(E, -1),
                requires_grad=False,
            )
            layer.w2_weight_bias = Parameter(
                torch.stack(gemm2_bias_shuffled).reshape(E, -1),
                requires_grad=False,
            )
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                cuda_mxfp4_decode_moe_supported,
                reserve_trtllm_mxfp4_moe_workspace,
            )

            layer.use_cuda_mxfp4_decode_moe = cuda_mxfp4_decode_moe_supported(
                layer,
                "situ",
                layer.w13_weight.shape[1] // 2,  # after the 128 padding
                self.hidden_size,
                self.with_bias,
                self.flashinfer_mxfp4_moe_precision,
            )
            reserve_trtllm_mxfp4_moe_workspace(
                layer=layer,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size_per_partition,
                precision=self.flashinfer_mxfp4_moe_precision,
            )
            return
        if self.use_aiter_moe:
            if getattr(layer, "w13_weight_bias", None) is not None:
                layer.w13_weight_bias.data = layer.w13_weight_bias.data.to(
                    torch.float32
                )
            if getattr(layer, "w2_weight_bias", None) is not None:
                layer.w2_weight_bias.data = layer.w2_weight_bias.data.to(torch.float32)

            e, n, k = layer.w13_weight.shape
            gate_up_interleaved = getattr(
                layer.moe_runner_config, "gate_up_interleaved", True
            )

            if gate_up_interleaved:
                layer.w13_weight.view(torch.uint8).copy_(
                    layer.w13_weight.data.view(torch.uint8)
                    .view(e, n // 2, 2, k)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .view(e, n, k)
                )
                layer.w13_weight_scale.data = (
                    layer.w13_weight_scale.data.view(e, n // 2, 2, -1)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .view(e, n, -1)
                )
                if getattr(layer, "w13_weight_bias", None) is not None:
                    layer.w13_weight_bias.data = (
                        layer.w13_weight_bias.data.view(-1, n // 2, 2)
                        .permute(0, 2, 1)
                        .contiguous()
                        .view(-1, n)
                    )

            # AITER selects the activation dtype at runtime. A8W4 takes precedence
            # and, together with A16W4, uses the preshuffled GU-interleaved layout.
            # A4W4 uses the generic separated layout instead; feeding it the
            # A16/A8 layout makes real-checkpoint MoE outputs nearly orthogonal.
            k3_situ = getattr(layer.moe_runner_config, "activation", None) == "situ"
            use_aiter_gu_interleave = (
                k3_situ and _aiter_situ_uses_gu_interleaved_weights()
            ) or (
                not k3_situ
                and envs.SGLANG_USE_AITER_MOE_GU_ITLV.get()
                and gate_up_interleaved
            )
            if use_aiter_gu_interleave:
                layer.w13_weight.data = shuffle_weight_a16w4(layer.w13_weight, 16, True)
                shuffled_w13_scale = shuffle_scale_a16w4(
                    layer.w13_weight_scale.view(-1, layer.w13_weight_scale.shape[-1]),
                    self.num_experts,
                    True,
                )

                layer.w2_weight.data = shuffle_weight_a16w4(layer.w2_weight, 16, False)
                shuffled_w2_scale = shuffle_scale_a16w4(
                    layer.w2_weight_scale.view(-1, layer.w2_weight_scale.shape[-1]),
                    self.num_experts,
                    False,
                )
            else:
                layer.w13_weight.data = shuffle_weight(
                    layer.w13_weight, is_guinterleave=False, gate_up=True
                )
                shuffled_w13_scale = shuffle_scale(
                    layer.w13_weight_scale.view(-1, layer.w13_weight_scale.shape[-1]),
                    experts_cnt=self.num_experts,
                    is_guinterleave=False,
                    gate_up=True,
                )
                layer.w2_weight.data = shuffle_weight(
                    layer.w2_weight, is_guinterleave=False, gate_up=False
                )
                shuffled_w2_scale = shuffle_scale(
                    layer.w2_weight_scale.view(-1, layer.w2_weight_scale.shape[-1]),
                    experts_cnt=self.num_experts,
                    is_guinterleave=False,
                    gate_up=False,
                )

            # shuffle_weight_a16w4(gate_up=True) above preshuffles w13 into aiter's
            # preshuffle + gate/up-interleaved layout. Tag the Parameter so apply()
            # can carry the metadata across .view(float4_e2m1fn_x2) and aiter's
            # fused_moe selects the preshuffle_on kernel family.
            layer.w13_weight.is_shuffled = True
            layer.w2_weight.is_shuffled = True
            # K3 SiTU w13 is GU-interleaved; only gfx950's INTERLEAVE reads this layout
            if is_gfx95_supported() and k3_situ and use_aiter_gu_interleave:
                layer.situ_gate_up_interleaved = True

            layer.w13_weight_scale = torch.nn.Parameter(
                shuffled_w13_scale, requires_grad=False
            )
            layer.w2_weight_scale = torch.nn.Parameter(
                shuffled_w2_scale, requires_grad=False
            )

            return

        if _is_cpu and _is_cpu_amx_available:
            _amx_process_weight_after_loading(layer, ["w13_weight", "w2_weight"])
            if use_intel_amx_backend(layer):
                packed_w13_weight_scale = torch.ops.sgl_kernel.convert_scale_packed(
                    layer.w13_weight_scale
                )
                packed_w2_weight_scale = torch.ops.sgl_kernel.convert_scale_packed(
                    layer.w2_weight_scale
                )
                layer.w13_weight_scale = Parameter(
                    packed_w13_weight_scale, requires_grad=False
                )
                layer.w2_weight_scale = Parameter(
                    packed_w2_weight_scale, requires_grad=False
                )
                if hasattr(layer, "w13_weight_bias"):
                    layer.w13_weight_bias = Parameter(
                        layer.w13_weight_bias.float(), requires_grad=False
                    )
                if hasattr(layer, "w2_weight_bias"):
                    layer.w2_weight_bias = Parameter(
                        layer.w2_weight_bias.float(), requires_grad=False
                    )
            return
        elif _is_xpu:
            # sgl-kernel-xpu's W4A16 grouped GEMM consumes the checkpoint MXFP4
            # layout as-is: packed e2m1 [E, N, K/2] uint8 plus N-outer ue8m0
            # scales [E, N, K/32] uint8, with GPT-OSS's interleaved
            # [gate_0, up_0, gate_1, up_1, ...] w13 row order (which is exactly
            # what the swiglu epilogue expects). A packed byte holds two e2m1
            # nibbles rather than an integer, so the torch dtype is only a
            # container label: the op accepts int8 or uint8, always casts to
            # uint8_t*, and decodes each nibble (sign bit included) as
            # float_e2m1_t -- a path selected by the explicit
            # use_mxfp4_w4a16=True that apply() passes, not by the weight dtype.
            # Biases stay bf16 (the launcher promotes them to fp32, which is how
            # the kernel accumulates them). Crucially there is no bf16 upcast of
            # the weights -- the whole point of MXFP4 on XPU.
            return
        elif self.is_deepgemm_moe_runner_backend_enabled():
            if self.with_bias:
                w13_weight_bias = layer.w13_weight_bias.to(torch.float32)
                w2_weight_bias = layer.w2_weight_bias.to(torch.float32)
                layer.w13_weight_bias = Parameter(w13_weight_bias, requires_grad=False)
                layer.w2_weight_bias = Parameter(w2_weight_bias, requires_grad=False)

            w13_weight_scale = layer.w13_weight_scale
            w2_weight_scale = layer.w2_weight_scale
            processed_w13_scale = []
            for idx, scale_uint8 in enumerate(w13_weight_scale):
                processed_w13_scale.append(scale_uint8)
            processed_w2_scale = []
            for idx, scale_uint8 in enumerate(w2_weight_scale):
                processed_w2_scale.append(scale_uint8)

            w13_scale = preprocess_mxfp4_scales(torch.stack(processed_w13_scale, dim=0))
            layer.w13_weight_scale = Parameter(w13_scale, requires_grad=False)
            w2_scale = preprocess_mxfp4_scales(torch.stack(processed_w2_scale, dim=0))
            layer.w2_weight_scale = Parameter(w2_scale, requires_grad=False)
        else:
            w13_weight = _dequant_mxfp4_to_bf16(
                layer.w13_weight, layer.w13_weight_scale
            )
            w2_weight = _dequant_mxfp4_to_bf16(layer.w2_weight, layer.w2_weight_scale)
            del layer.w13_weight
            del layer.w2_weight
            del layer.w13_weight_scale
            del layer.w2_weight_scale
            layer.w13_weight = Parameter(w13_weight.data, requires_grad=False)
            layer.w2_weight = Parameter(w2_weight.data, requires_grad=False)
        torch.cuda.empty_cache()

    def _process_weights_for_sm90_cutlass(self, layer):
        """De-interleave + pad + halving-swap + byte-interleave MXFP4 weights
        for FlashInfer's SM90 ``cutlass_fused_moe(use_w4_group_scaling=True)``
        path (PR #3084).

        The cutlass kernel needs (a) K (contraction dim) % 128 == 0, and (b)
        ``fc1_expert_weights`` in halved ``[up; gate]`` order -- the
        ``compute_with_experts`` reference in FlashInfer's
        ``test_trtllm_cutlass_fused_moe.py`` splits
        ``w3, w1 = chunk(W, 2, dim=0)`` and uses w3 as up, w1 as gate.

        GPT-OSS's HF layout is *interleaved* ``[g_0, u_0, g_1, u_1, ..., g_{N-1}, u_{N-1}]``
        (each pair occupies two adjacent rows). The mxfp4 weight loader does
        a naive copy, so our unpadded buffer is interleaved post-load. We
        de-interleave (even rows -> gate, odd rows -> up), pad each half from
        N_un to N_pad, concatenate as halved ``[up; gate]``, and then run
        FlashInfer's byte / scale interleave helpers.
        """
        sf_block_size = 32  # MXFP4 group size

        # Sizes from the unpadded loaded buffers.
        N_un = layer.w13_weight.shape[1] // 2  # intermediate (unpadded)
        K_un = (
            layer.w13_weight.shape[2] * 2
        )  # hidden (unpadded, *2 because packed 4-bit)
        N_pad = self._padded_intermediate
        K_pad = self._padded_hidden
        # Use the local expert count (matches the existing buffer allocation in
        # create_weights) so the SM90 cutlass path remains correct under
        # Expert Parallelism. `self.num_experts` is the *global* count.
        E = layer.num_local_experts
        device = layer.w13_weight.device
        bias_dtype = layer.w13_weight_bias.dtype

        # ---- De-interleave + pad w13 weight/scale/bias to halved [up; gate]
        # Even rows of HF = gate, odd rows = up. After splitting we pad each
        # half along its row dim (N) from N_un to N_pad with zeros, and along
        # its last dim (K) from K_un (or K_un / sf_block_size) to K_pad.

        _interleaved = getattr(layer.moe_runner_config, "gate_up_interleaved", True)

        # FusedMoE may have rounded hidden up (GPT-OSS 2880 -> 3072) BEFORE
        # create_weights, so K_un above is that rounded value, not the
        # checkpoint's K. The loader never writes the trailing columns, so they
        # keep the scale buffer's _UE8M0_ONE (2^0) fill -- far above a real
        # per-expert max. Humming derives its residual from each expert's
        # min/max E8M0 exponent, so letting those columns through would shift
        # the residual and perturb the REAL weights. Copy only the checkpoint's
        # columns and let the preserve_expert_range fill cover the rest; the
        # packed weights there are zero, so the scale is numerically inert.
        K_real = min(getattr(self, "_unpadded_hidden", None) or K_un, K_un)
        # ceil: a partial trailing group is still real and must be kept.
        w13_scale_real = -(-K_real // sf_block_size)

        def _stack_up_gate_w13(
            unpadded_w13, last_pad, last_un, preserve_expert_range=False, last_real=None
        ):
            # unpadded_w13: [E, 2*N_un, last_un]
            # Returns: [E, 2*N_pad, last_pad] in [up_padded; gate_padded] order.
            if _interleaved:
                gate_rows = unpadded_w13[:, 0::2, :]  # [E, N_un, last_un]
                up_rows = unpadded_w13[:, 1::2, :]  # [E, N_un, last_un]
            else:
                # Non-interleaved: first half=gate, second half=up
                gate_rows = unpadded_w13[:, :N_un, :]
                up_rows = unpadded_w13[:, N_un:, :]
            out = torch.zeros(
                E, 2 * N_pad, last_pad, dtype=unpadded_w13.dtype, device=device
            )
            if preserve_expert_range:
                # Humming derives one residual from each expert's min/max E8M0
                # exponents. Fill padding with an existing expert value so
                # padding cannot change that range.
                out.copy_(unpadded_w13[:, :1, :1])
            # When protecting the expert range, stop at the checkpoint's K so
            # the stale tail is covered by the fill instead of copied through.
            copy_un = (
                min(last_real, last_un)
                if (preserve_expert_range and last_real is not None)
                else last_un
            )
            # First half: up (with row + col padding zeros).
            out[:, :N_un, :copy_un] = up_rows[:, :, :copy_un]
            # Second half: gate.
            out[:, N_pad : N_pad + N_un, :copy_un] = gate_rows[:, :, :copy_un]
            return out

        w13_padded = _stack_up_gate_w13(
            layer.w13_weight.data.view(torch.uint8), K_pad // 2, K_un // 2
        )
        w13_scale_padded = _stack_up_gate_w13(
            layer.w13_weight_scale.data,
            K_pad // sf_block_size,
            K_un // sf_block_size,
            preserve_expert_range=self._use_sm90_humming,
            last_real=w13_scale_real,
        )
        # Bias: same de-interleave on dim=-1.
        if _interleaved:
            w13_bias_gate = layer.w13_weight_bias.data[:, 0::2]  # [E, N_un]
            w13_bias_up = layer.w13_weight_bias.data[:, 1::2]  # [E, N_un]
        else:
            w13_bias_gate = layer.w13_weight_bias.data[:, :N_un]
            w13_bias_up = layer.w13_weight_bias.data[:, N_un:]
        w13_bias_padded = torch.zeros(E, 2 * N_pad, dtype=bias_dtype, device=device)
        w13_bias_padded[:, :N_un] = w13_bias_up
        w13_bias_padded[:, N_pad : N_pad + N_un] = w13_bias_gate

        def _pad_w2_3d(
            unpadded, last_pad, last_un, preserve_expert_range=False, k_real=None
        ):
            out = torch.zeros(E, K_pad, last_pad, dtype=unpadded.dtype, device=device)
            if preserve_expert_range:
                out.copy_(unpadded[:, :1, :1])
            # Same stale-tail exclusion as _stack_up_gate_w13, on w2's K rows.
            k_copy = (
                min(k_real, K_un)
                if (preserve_expert_range and k_real is not None)
                else K_un
            )
            out[:, :k_copy, :last_un] = unpadded[:, :k_copy, :]
            return out

        # ---- w2 (no halving, just pad to [E, K_pad, N_pad/2]) ----------------
        w2_padded = _pad_w2_3d(
            layer.w2_weight.data.view(torch.uint8), N_pad // 2, N_un // 2
        )
        w2_scale_padded = _pad_w2_3d(
            layer.w2_weight_scale.data,
            N_pad // sf_block_size,
            N_un // sf_block_size,
            preserve_expert_range=self._use_sm90_humming,
            k_real=K_real,
        )
        w2_bias_padded = torch.zeros(E, K_pad, dtype=bias_dtype, device=device)
        w2_bias_padded[:, :K_un] = layer.w2_weight_bias.data

        # ---- Per-expert SwiGLU scalars (read from runner config, fallback to GPT-OSS defaults)
        _sm90_alpha = getattr(layer.moe_runner_config, "gemm1_alpha", None) or 1.702
        _sm90_limit = getattr(layer.moe_runner_config, "gemm1_clamp_limit", None) or 7.0
        layer.swiglu_alpha = Parameter(
            torch.full((E,), _sm90_alpha, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        layer.swiglu_beta = Parameter(
            torch.full((E,), 1.0, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        layer.swiglu_limit = Parameter(
            torch.full((E,), _sm90_limit, dtype=torch.float32, device=device),
            requires_grad=False,
        )

        # ---- FlashInfer SM90 byte / scale interleave -----------------------
        # The padded buffers above are contiguous by construction (allocated
        # via torch.zeros + slice assignment), so we feed them straight in.
        if self._use_sm90_humming:
            from flashinfer.fused_moe import (
                preprocess_moe_weights_for_sm90_mixed_gemm_humming,
            )

            w13_il, w13_scale_il, w13_residual = (
                preprocess_moe_weights_for_sm90_mixed_gemm_humming(
                    w13_padded, w13_scale_padded
                )
            )
            w2_il, w2_scale_il, w2_residual = (
                preprocess_moe_weights_for_sm90_mixed_gemm_humming(
                    w2_padded, w2_scale_padded
                )
            )
            # Humming keeps the FP4->FP8 exponent-bias compensation in the
            # epilogue. FlashInfer #4431 consumes these in local expert order.
            layer.w13_humming_residual_scale = Parameter(
                (w13_residual * 64.0).contiguous(), requires_grad=False
            )
            layer.w2_humming_residual_scale = Parameter(
                (w2_residual * 64.0).contiguous(), requires_grad=False
            )
            layer.humming_fc2_act_scale = Parameter(
                torch.ones((), dtype=torch.float32, device=device),
                requires_grad=False,
            )
        else:
            w13_il = interleave_moe_weights_for_sm90_mixed_gemm(w13_padded, "fp4")
            w2_il = interleave_moe_weights_for_sm90_mixed_gemm(w2_padded, "fp4")
            w13_scale_il = interleave_moe_scales_for_sm90_mixed_gemm(
                w13_scale_padded, group_size=sf_block_size
            )
            w2_scale_il = interleave_moe_scales_for_sm90_mixed_gemm(
                w2_scale_padded, group_size=sf_block_size
            )

        layer.w13_weight = Parameter(w13_il, requires_grad=False)
        layer.w2_weight = Parameter(w2_il, requires_grad=False)
        layer.w13_weight_scale = Parameter(w13_scale_il, requires_grad=False)
        layer.w2_weight_scale = Parameter(w2_scale_il, requires_grad=False)
        layer.w13_weight_bias = Parameter(w13_bias_padded, requires_grad=False)
        layer.w2_weight_bias = Parameter(w2_bias_padded, requires_grad=False)

        torch.cuda.empty_cache()

    def _process_weights_for_sm120_cutlass(self, layer):
        """Prepare GPT-OSS MXFP4 experts for FlashInfer CUTLASS on SM120.

        GPT-OSS stores gate/up rows pair-wise as
        ``[gate_0, up_0, gate_1, up_1, ...]``. FlashInfer's fused MoE consumes
        two contiguous halves in ``[up; gate]`` order. Build that layout after
        checkpoint loading so padding cannot move the split, pad both GEMMs to
        CUTLASS's 128-element alignment, and swizzle the native E8M0 scales for
        the SM120 MXFP8-by-MXFP4 kernels. Packed FP4 weight bytes themselves do
        not need an SM120 permutation.
        """
        from flashinfer import block_scale_interleave

        sf_block_size = 32
        N_un = layer.w13_weight.shape[1] // 2
        K_un = layer.w13_weight.shape[2] * 2
        N_pad = self._padded_intermediate
        K_pad = self._padded_hidden
        E = layer.num_local_experts
        device = layer.w13_weight.device

        def _stack_up_gate_w13(unpadded, last_pad, last_un):
            gate_rows = unpadded[:, 0::2, :]
            up_rows = unpadded[:, 1::2, :]
            out = torch.zeros(
                E, 2 * N_pad, last_pad, dtype=unpadded.dtype, device=device
            )
            out[:, :N_un, :last_un] = up_rows
            out[:, N_pad : N_pad + N_un, :last_un] = gate_rows
            return out

        w13_padded = _stack_up_gate_w13(layer.w13_weight.data, K_pad // 2, K_un // 2)
        w13_scale_padded = _stack_up_gate_w13(
            layer.w13_weight_scale.data,
            K_pad // sf_block_size,
            K_un // sf_block_size,
        )

        bias_dtype = layer.w13_weight_bias.dtype
        w13_bias_padded = torch.zeros(E, 2 * N_pad, dtype=bias_dtype, device=device)
        w13_bias_padded[:, :N_un] = layer.w13_weight_bias.data[:, 1::2]
        w13_bias_padded[:, N_pad : N_pad + N_un] = layer.w13_weight_bias.data[:, 0::2]

        def _pad_w2_3d(unpadded, last_pad, last_un):
            out = torch.zeros(E, K_pad, last_pad, dtype=unpadded.dtype, device=device)
            out[:, :K_un, :last_un] = unpadded[:, :K_un, :]
            return out

        w2_padded = _pad_w2_3d(layer.w2_weight.data, N_pad // 2, N_un // 2)
        w2_scale_padded = _pad_w2_3d(
            layer.w2_weight_scale.data,
            N_pad // sf_block_size,
            N_un // sf_block_size,
        )
        w2_bias_padded = torch.zeros(E, K_pad, dtype=bias_dtype, device=device)
        w2_bias_padded[:, :K_un] = layer.w2_weight_bias.data

        w13_scale_interleaved = block_scale_interleave(w13_scale_padded)
        w2_scale_interleaved = block_scale_interleave(w2_scale_padded)

        layer.w13_weight = Parameter(w13_padded, requires_grad=False)
        layer.w2_weight = Parameter(w2_padded, requires_grad=False)
        layer.w13_weight_scale = Parameter(
            w13_scale_interleaved.reshape_as(w13_scale_padded),
            requires_grad=False,
        )
        layer.w2_weight_scale = Parameter(
            w2_scale_interleaved.reshape_as(w2_scale_padded),
            requires_grad=False,
        )
        layer.w13_weight_bias = Parameter(w13_bias_padded, requires_grad=False)
        layer.w2_weight_bias = Parameter(w2_bias_padded, requires_grad=False)

        layer.swiglu_alpha = Parameter(
            torch.full((E,), 1.702, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        layer.swiglu_beta = Parameter(
            torch.ones(E, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        layer.swiglu_limit = Parameter(
            torch.full((E,), 7.0, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        # The MXFP4 ABI uses a neutral global weight scale for each GEMM.
        layer.mxfp4_weight_global_scale = Parameter(
            torch.ones(E, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        layer._mxfp4_backend = "flashinfer_cutlass_sm120"
        torch.cuda.empty_cache()

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        moe_runner_backend = get_moe_runner_backend()
        if (
            self.use_deep_gemm
            and get_platform().is_sail
            and moe_runner_config.silu_clamp_mode == "post"
        ):
            if not (get_moe_a2a_backend().is_none() or self.use_mega_moe):
                raise ValueError(
                    "SAIL MXFP4 post-SiLU MoE requires standard dispatch or MegaMoE"
                )
            if (
                moe_runner_config.activation != "silu"
                or not moe_runner_config.is_gated
                or moe_runner_config.gate_up_interleaved
                or moe_runner_config.gemm1_alpha is not None
                or moe_runner_config.gemm1_clamp_limit is None
                or moe_runner_config.swiglu_limit is not None
                or moe_runner_config.apply_router_weight_on_input
                or moe_runner_config.no_combine
                or self.with_bias
            ):
                raise ValueError(
                    "SAIL MXFP4 requires split, unbiased gate/up weights, "
                    "a post-SiLU limit, and router weights on the expert outputs"
                )
            if (
                self.use_deepgemm_mxfp4_w4a8
                or self.use_deepgemm_mxfp4_w4a16_mma
                or self.use_deepgemm_mxfp4_w4a16_valu
            ):
                raise ValueError("SAIL MXFP4 post-SiLU MoE requires W4A4")
            if self.use_mega_moe:
                # Step5 calls the local MegaMoE forward with the prepared weights.
                return

        if self.use_mega_moe and moe_runner_backend.is_flashinfer_mxfp4():
            # MegaMoE uses this method for weight preparation only and calls
            # DeepGEMM directly instead of dispatching through a MoeRunner.
            return

        if moe_runner_backend.is_auto():
            # Must match apply() priority: aiter first.
            if self.use_aiter_moe:
                moe_runner_backend = MoeRunnerBackend.AITER
            elif self.is_deepgemm_moe_runner_backend_enabled():
                moe_runner_backend = MoeRunnerBackend.DEEP_GEMM
            else:
                moe_runner_backend = MoeRunnerBackend.TRITON

        if _is_sail and moe_runner_backend.is_deep_gemm():
            # Shared-expert alt stream still reads the routed MoE input during
            # CUDA graph capture; avoid combine overwriting that buffer.
            moe_runner_config.inplace = False
            import sglang.srt.layers.moe.moe_runner.ppu_deepgemm_moe  # noqa: F401 – triggers @register_fused_func

        if moe_runner_backend.is_aiter():
            # MXFP4 hard-codes Swiglu in the AITER kernel path, so the
            # checkpoint's "silu" has to be translated. K3's SiTU is the one
            # activation the kernel selects on its own -- leave it alone.
            aiter_config = moe_runner_config
            if aiter_config.activation != "situ":
                aiter_config = replace(aiter_config, activation="swiglu")
            self.runner = MoeRunner(moe_runner_backend, aiter_config)
        elif (
            moe_runner_backend.is_triton()
            or moe_runner_backend.is_marlin()
            or moe_runner_backend.is_deep_gemm()
        ):
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
        elif moe_runner_backend.is_flashinfer_mxfp4() and self._fi_kernel in (
            "cutlass_sm90",
            "cutlass_sm120",
            "trtllm_sm100",
        ):
            if (
                self._fi_kernel != "trtllm_sm100"
                and moe_runner_config.activation == "situ"
            ):
                # The CUTLASS runners read gemm1_alpha/gemm1_clamp_limit as
                # GPT-OSS SwiGLU scalars; SiTU needs flashinfer-ai/flashinfer#4209.
                raise NotImplementedError(
                    f"moe_runner_backend=flashinfer_mxfp4 ({self._fi_kernel}) does "
                    "not implement the SiTU activation; use "
                    "--moe-runner-backend marlin."
                )
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
        else:
            raise NotImplementedError(
                f"Mxfp4MoEMethod has no MoeRunner for backend={moe_runner_backend} "
                f"/ _fi_kernel={self._fi_kernel}."
            )

    def _apply_sm90_cutlass(self, layer, dispatch_output):
        """SM90 MXFP4 x BF16/FP8 MoE via FlashInfer's mixed-input kernels.

        Routed through the unified ``MoeRunner``; this helper only builds the
        quant_info. The actual kernel call lives in
        :mod:`sglang.srt.layers.moe.moe_runner.flashinfer_cutlass`.
        """
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
            FlashInferCutlassMxfp4MoeQuantInfo,
        )

        quant_info = FlashInferCutlassMxfp4MoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_scale=layer.w13_weight_scale,
            w2_weight_scale=layer.w2_weight_scale,
            w13_humming_residual_scale=getattr(
                layer, "w13_humming_residual_scale", None
            ),
            w2_humming_residual_scale=getattr(layer, "w2_humming_residual_scale", None),
            humming_fc2_act_scale=getattr(layer, "humming_fc2_act_scale", None),
            w13_bias=layer.w13_weight_bias,
            w2_bias=layer.w2_weight_bias,
            swiglu_alpha=layer.swiglu_alpha,
            swiglu_beta=layer.swiglu_beta,
            swiglu_limit=layer.swiglu_limit,
            padded_hidden=self._padded_hidden,
        )
        return self.runner.run(dispatch_output, quant_info)

    def _apply_marlin(self, layer, dispatch_output):
        """MXFP4 x BF16 MoE via the Marlin runner. The quant_info (incl. the
        dispatcher's EP mapping) is shared with
        :class:`~sglang.srt.layers.quantization.mxfp4_marlin_moe.Mxfp4MarlinMoEMethod`;
        only the input padding is local (``hidden_size`` is pre-rounded to the
        Marlin-padded width at create_weights)."""
        from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
            build_marlin_moe_quant_info,
        )

        x = dispatch_output.hidden_states
        if x.shape[-1] == self.hidden_size:
            x_padded = x
        else:
            x_padded = torch.nn.functional.pad(
                x, (0, self.hidden_pad), mode="constant", value=0.0
            )
        quant_info = build_marlin_moe_quant_info(layer)
        return self.runner.run(
            dispatch_output._replace(hidden_states=x_padded), quant_info
        )

    def _apply_sm120_cutlass(self, layer, dispatch_output):
        """SM120 GPT-OSS MXFP8 x MXFP4 MoE via FlashInfer CUTLASS."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
            FlashInferCutlassMxfp4MoeQuantInfo,
        )

        quant_info = FlashInferCutlassMxfp4MoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_scale=layer.w13_weight_scale,
            w2_weight_scale=layer.w2_weight_scale,
            mxfp4_weight_global_scale=layer.mxfp4_weight_global_scale,
            w13_bias=layer.w13_weight_bias,
            w2_bias=layer.w2_weight_bias,
            swiglu_alpha=layer.swiglu_alpha,
            swiglu_beta=layer.swiglu_beta,
            swiglu_limit=layer.swiglu_limit,
            padded_hidden=self._padded_hidden,
        )
        return self.runner.run(dispatch_output, quant_info)

    def _apply_sm100_trtllm_gen(self, layer, dispatch_output):
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmGenMxfp4MoeQuantInfo,
        )
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        routing_bias = layer._situ_routing_bias_bf16
        topk_output = dispatch_output.topk_output
        if (
            self.moe_runner_config.activation == "situ"
            and routing_bias is None
            and TopKOutputChecker.format_is_bypassed(topk_output)
        ):
            correction_bias = topk_output.topk_config.correction_bias
            if correction_bias is not None:
                routing_bias = correction_bias.to(torch.bfloat16)
                layer._situ_routing_bias_bf16 = routing_bias

        quant_info = FlashInferTrtllmGenMxfp4MoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_scale=layer.w13_weight_scale,
            w2_weight_scale=layer.w2_weight_scale,
            w13_weight_bias=layer.w13_weight_bias,
            w2_weight_bias=layer.w2_weight_bias,
            gemm1_alpha=layer.gemm1_alpha,
            gemm1_beta=layer.gemm1_beta,
            gemm1_clamp_limit=layer.gemm1_clamp_limit,
            global_num_experts=layer.num_experts,
            local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
            local_num_experts=layer.num_local_experts,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
            hidden_size=self.hidden_size,
            flashinfer_mxfp4_moe_precision=self.flashinfer_mxfp4_moe_precision,
            routing_bias=routing_bias,
            use_cuda_mxfp4_decode_moe=layer.use_cuda_mxfp4_decode_moe,
        )
        return self.runner.run(dispatch_output, quant_info)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import (
            DispatchOutputChecker,
            StandardCombineInput,
        )
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        if _is_sail and (
            self.use_deepgemm_mxfp4_w4a16_valu or self.use_deepgemm_mxfp4_w4a16_mma
        ):
            from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

            quant_info = DeepGemmMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                use_mxfp4_w4a16=True,
                w13_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                block_shape=[0, 32],
            )
            return self.runner.run(dispatch_output, quant_info)

        if self.use_deep_gemm:
            # Handles standard AND deepep_ll/deepep_normal dispatch formats via
            # the runner's registered pre/post-permute functions. Must run
            # before the `.topk_output` unpack below: deepep dispatch outputs
            # carry topk_ids/topk_weights directly and have no `.topk_output`.
            from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

            if _is_sail:
                if self.use_deepgemm_mxfp4_w4a8:
                    quant_info = DeepGemmMoeQuantInfo(
                        w13_weight=layer.w13_weight,
                        w2_weight=layer.w2_weight,
                        use_mxfp4_w4a8=True,
                        per_channel_quant=True,
                        w13_scale=layer.w13_weight_scale,
                        w2_scale=layer.w2_weight_scale,
                        w13_inv_scale=layer.w13_weight_inv_scale,
                        w2_inv_scale=layer.w2_weight_inv_scale,
                    )
                    return self.runner.run(dispatch_output, quant_info)
                # PPU fused none+deep_gemm path is FP4xFP4 (physical K matches).
                quant_info = DeepGemmMoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    b13=layer.w13_weight_bias if self.with_bias else None,
                    b2=layer.w2_weight_bias if self.with_bias else None,
                    use_mxfp4=True,
                    w13_scale=layer.w13_weight_scale,
                    w2_scale=layer.w2_weight_scale,
                    block_shape=[0, 16],
                )
            else:
                # SM100+: FP8 activations + FP4 weights via DeepGEMM recipes.
                quant_info = DeepGemmMoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    use_fp8=True,
                    w13_scale=layer.w13_weight_scale,
                    w2_scale=layer.w2_weight_scale,
                    block_shape=[128, 128],
                    is_fp4_experts=True,
                )
            return self.runner.run(dispatch_output, quant_info)

        # Same constraint as the deep_gemm branch above: the AITER runner also
        # serves the DeepEP formats (deepep_normal / deepep_ll), which carry
        # topk_ids/topk_weights directly and have no `.topk_output` to unpack.
        if self.use_aiter_moe and DispatchOutputChecker.format_is_deepep(
            dispatch_output
        ):
            return self._apply_aiter(layer, dispatch_output)

        x = dispatch_output.hidden_states
        if not self.is_deepgemm_moe_runner_backend_enabled():
            topk_output = dispatch_output.topk_output
        if _is_cpu:
            if use_intel_amx_backend(layer):
                from sglang.srt.layers.moe.topk import apply_topk_weights_cpu

                topk_weights, topk_ids, _ = dispatch_output.topk_output
                x, topk_weights = apply_topk_weights_cpu(
                    self.moe_runner_config.apply_router_weight_on_input, topk_weights, x
                )
                output = torch.ops.sgl_kernel.fused_experts_cpu(
                    x,
                    layer.w13_weight,
                    layer.w2_weight,
                    topk_weights,
                    topk_ids,
                    False,  # inplace See [Note] inplace should be False in fused_experts.
                    CPUQuantMethod.MXFP4,
                    layer.w13_weight_scale,  # w1_scale
                    layer.w2_weight_scale,  # w2_scale
                    None,  # w1_zp
                    None,  # w2_zp
                    None,  # block_size
                    getattr(layer, "w13_weight_bias", None),
                    getattr(layer, "w2_weight_bias", None),
                    layer.moe_runner_config.gemm1_alpha,
                    layer.moe_runner_config.gemm1_clamp_limit,
                    True,  # is_vnni
                    layer.moe_runner_config.activation,  # activation
                )
            else:
                from sglang.srt.layers.moe.fused_moe_native import moe_forward_native

                output = moe_forward_native(
                    layer,
                    x,
                    topk_output,
                    self.moe_runner_config,
                )
            return StandardCombineInput(hidden_states=output)

        if _is_xpu:
            # sgl-kernel-xpu path: moe_grouped_mm_nt_xe20_w4a16 consumes the
            # packed MXFP4 weights directly, so no dequantization happens.
            from sgl_kernel import fused_experts as sgl_fused_experts

            assert TopKOutputChecker.format_is_standard(topk_output)
            topk_weights, topk_ids, _ = topk_output
            topk_weights, topk_ids = route_dropped_experts_to_local(
                topk_weights=topk_weights, topk_ids=topk_ids
            )
            moe_runner_config = self.moe_runner_config
            output = sgl_fused_experts(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                b1=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
                use_mxfp4_w4a16=True,
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                activation=moe_runner_config.activation,
                routed_scaling_factor=moe_runner_config.routed_scaling_factor,
                # GPT-OSS clamped swiglu: gate*sigmoid(gate*alpha)*(up+1). Passing
                # gemm1_alpha selects it, and gemm1_limit is required with it.
                gemm1_alpha=moe_runner_config.gemm1_alpha,
                gemm1_limit=moe_runner_config.gemm1_clamp_limit,
                swiglu_limit=moe_runner_config.swiglu_limit,
            )
            return StandardCombineInput(hidden_states=output)

        if self.use_marlin:
            assert TopKOutputChecker.format_is_standard(topk_output)
            return self._apply_marlin(layer, dispatch_output)
        if self._fi_kernel == "cutlass_sm90":
            return self._apply_sm90_cutlass(layer, dispatch_output)
        if self._fi_kernel == "cutlass_sm120":
            return self._apply_sm120_cutlass(layer, dispatch_output)
        if self.use_flashinfer:
            return self._apply_sm100_trtllm_gen(layer, dispatch_output)
        if self.use_aiter_moe:
            return self._apply_aiter(layer, dispatch_output)

        backend = self.runner.runner_backend
        if backend.is_deep_gemm():
            from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

            quant_info = DeepGemmMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                b13=layer.w13_weight_bias if self.with_bias else None,
                b2=layer.w2_weight_bias if self.with_bias else None,
                use_mxfp4=True,
                w13_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                block_shape=[0, 16],
            )
        elif backend.is_triton():
            quant_info = TritonMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                b13=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
            )
        else:
            raise NotImplementedError("Unsupported runner backend: %s" % backend)
        return self.runner.run(dispatch_output, quant_info)

    def _apply_aiter(self, layer, dispatch_output) -> CombineInput:
        """MXFP4 MoE via the AITER runner.

        Reads only ``hidden_states`` off the dispatch output, so it serves the
        standard and the DeepEP formats alike; the routing tensors are resolved
        by the runner's registered permute hooks.
        """
        from sglang.srt.layers.moe.moe_runner.aiter import (
            AiterMoeQuantInfo,
            AiterQuantType,
        )

        x = dispatch_output.hidden_states
        if hasattr(torch, "float4_e2m1fn_x2"):
            w13_weight = layer.w13_weight.view(torch.float4_e2m1fn_x2)
            w2_weight = layer.w2_weight.view(torch.float4_e2m1fn_x2)
        else:
            w13_weight = layer.w13_weight
            w2_weight = layer.w2_weight

        # `.view()` creates a fresh tensor that drops the `is_shuffled`
        # marker we set in process_weights_after_loading. Re-tag it so the
        # downstream aiter.fused_moe selects preshuffle_on kernels.
        if getattr(layer.w13_weight, "is_shuffled", False):
            w13_weight.is_shuffled = True
            w2_weight.is_shuffled = True

        # Skip the explicit pad if x already arrives at the padded
        # hidden_size (the upstream RMSNorm fused the pad into its
        # output — see RMSNorm.x_pad_to_multiple). Saves a separate
        # zero-pad kernel launch per layer.
        if x.shape[-1] == self.hidden_size:
            x_padded = x
        else:
            x_padded = torch.nn.functional.pad(
                x, (0, self.hidden_pad), mode="constant", value=0.0
            )
        fused_moe_kwargs = None
        if getattr(layer, "situ_gate_up_interleaved", False):
            from aiter.ops.flydsl.moe_common import GateMode

            fused_moe_kwargs = {"gate_mode": GateMode.INTERLEAVE.value}
        quant_info = AiterMoeQuantInfo(
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            quant_type=AiterQuantType.PER_1X32,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            b13=layer.w13_weight_bias if self.with_bias else None,
            b2=layer.w2_weight_bias if self.with_bias else None,
            expert_mask=layer.dispatcher.expert_mask_gpu,
            doweight_stage1=self.moe_runner_config.apply_router_weight_on_input,
            hidden_pad=self.hidden_pad,
            intermediate_pad=self.intermediate_pad,
            fused_moe_kwargs=fused_moe_kwargs,
            # Applies swiglu clamp for GPT-OSS-style activations. K3 SiTU
            # uses gemm1_clamp_limit as linear_beta, which is forwarded by
            # the AITER runner and must not be treated as swiglu_limit.
            swiglu_limit=(
                0.0
                if self.moe_runner_config.activation == "situ"
                else (
                    self.moe_runner_config.gemm1_clamp_limit
                    or self.moe_runner_config.swiglu_limit
                    or 0.0
                )
            ),
        )
        return self.runner.run(
            dispatch_output._replace(hidden_states=x_padded), quant_info
        )


class Mxfp4DynamicQuantMoEMethod(FusedMoEMethodBase):
    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )

        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # Allocate 2 scales for w1 and w3 respectively.
        # They will be combined to a single scale after weight loading.
        w13_weight_scale = torch.nn.Parameter(
            torch.ones(num_experts, 2, dtype=torch.float32), requires_grad=False
        )
        w2_weight_scale = torch.nn.Parameter(
            torch.ones(num_experts, dtype=torch.float32), requires_grad=False
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        # Add the quantization method used (per tensor/grouped/channel)
        # to ensure the weight scales are loaded in properly
        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.TENSOR.value}
        )

        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def mxfp4_quantize(self, w):
        w_shape = w.shape
        w_need_reshape = True if w.dim() != 2 else False

        if w_need_reshape:
            w_last_dim_size = w_shape[-1]
            w = w.view(-1, w_last_dim_size)

        w, mx_scales = dynamic_mxfp4_quant(w)

        if w_need_reshape:
            w_new_shape = w_shape[:-1] + (w.shape[-1],)
            w = w.view(w_new_shape)

        mx_scales = e8m0_shuffle(mx_scales)

        return w, mx_scales

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if get_moe_a2a_backend().is_mori() and hasattr(layer, "dispatcher"):
            # Resolve MORI dtype overrides and build the EPv2 op before KV cache
            # sizing. No weight_dtype keeps bf16 dispatch, the validated default here.
            layer.dispatcher.set_quant_config({})

        w13, w13_mx_scales = self.mxfp4_quantize(layer.w13_weight.data)
        w2, w2_mx_scales = self.mxfp4_quantize(layer.w2_weight.data)

        # Pre-shuffle weight
        is_shuffled = _is_shuffle_moe_mxfp4
        if is_shuffled:
            w13 = shuffle_weight(w13.contiguous(), (16, 16))
            w2 = shuffle_weight(w2.contiguous(), (16, 16))

        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w13_weight.is_shuffled = is_shuffled
        layer.w13_weight_scale = torch.nn.Parameter(w13_mx_scales, requires_grad=False)

        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        layer.w2_weight.is_shuffled = is_shuffled
        layer.w2_weight_scale = torch.nn.Parameter(w2_mx_scales, requires_grad=False)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_auto() and get_moe_a2a_backend().supports_aiter():
            moe_runner_backend = MoeRunnerBackend.AITER

        if moe_runner_backend.is_aiter():
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
        else:
            # TODO(cwan): refactor other backends
            pass

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.aiter import (
            AiterMoeQuantInfo,
            AiterQuantType,
        )

        if hasattr(torch, "float4_e2m1fn_x2"):
            w13_weight = layer.w13_weight.view(torch.float4_e2m1fn_x2)
            w2_weight = layer.w2_weight.view(torch.float4_e2m1fn_x2)
        else:
            w13_weight = layer.w13_weight
            w2_weight = layer.w2_weight

        if hasattr(layer.w13_weight, "is_shuffled"):
            w13_weight.is_shuffled = True
            w2_weight.is_shuffled = True

        quant_info = AiterMoeQuantInfo(
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            quant_type=AiterQuantType.PER_1X32,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            expert_mask=layer.dispatcher.expert_mask_gpu,
        )
        return self.runner.run(dispatch_output, quant_info)


class Mxfp4OnlineLinearMethod(UnquantizedLinearMethod):
    """Load BF16 weights into MXFP4 and quantize activations per token/block."""

    def __init__(self):
        if (
            _is_hip
            or not torch.cuda.is_available()
            or not (10, 0) <= get_device_capability() < (11, 0)
        ):
            raise ValueError("Online MXFP4 linear requires a CUDA Blackwell GPU")

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        import deep_gemm
        from deep_gemm.utils import per_token_cast_to_fp4

        n, k = layer.weight.shape
        if layer.weight.dtype != torch.bfloat16 or k % 128:
            raise ValueError(
                "Online MXFP4 linear requires BF16 weights and K % 128 == 0"
            )
        weight, scale = per_token_cast_to_fp4(
            layer.weight.data, use_ue8m0=True, gran_k=32
        )
        scale = deep_gemm.transform_sf_into_required_layout(scale, n, k, (1, 32))
        layer.weight.data = weight
        layer.register_parameter("weight_scale", Parameter(scale, requires_grad=False))

    def apply(self, layer, x, bias=None):
        import deep_gemm
        from flashinfer.quantization.fp4_quantization import SfLayout, mxfp4_quantize

        shape = x.shape
        x = x.reshape(-1, shape[-1])
        m, k = x.shape
        result = x.new_empty((m, layer.weight.shape[0]))
        if m:
            if x.dtype != torch.bfloat16:
                raise ValueError("Online MXFP4 linear requires BF16 activations")
            packed, scale = mxfp4_quantize(
                x, backend="cuda", sfLayout=SfLayout.layout_linear
            )
            scale = scale.view(m, k // 32).view(torch.int32)
            # TMA needs a 16-byte aligned leading dimension, including M=1.
            if m % 4:
                scale = torch.nn.functional.pad(scale, (0, 0, 0, (-m) % 4))
            scale = scale.T.contiguous().T[:m]
            deep_gemm.fp4_gemm_nt(
                (packed.view(torch.int8), scale),
                (layer.weight, layer.weight_scale),
                result,
                recipe=(1, 1, 32),
                disable_ue8m0_cast=True,
            )
        if bias is not None:
            result.add_(bias)
        return result.view(*shape[:-1], layer.weight.shape[0])

    def apply_into(self, layer, x, output, bias=None):
        return output.copy_(self.apply(layer, x, bias))
