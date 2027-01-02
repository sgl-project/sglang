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
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
from torch.nn.parameter import Parameter

# Silence the TRT-LLM cutlass autotune trace embedded inside FlashInfer's
# cutlass_fused_moe. Its C++ logger reads TLLM_LOG_LEVEL on first kernel launch;
# setdefault preserves any explicit user override.
os.environ.setdefault("TLLM_LOG_LEVEL", "INFO")
from sglang.srt.environ import envs
from sglang.srt.layers.amx_utils import (
    CPUQuantMethod,
    _amx_process_weight_after_loading,
)
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.host_backed_experts import allocate_host_backed_weight
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_moe_runner_backend,
    route_dropped_experts_to_local,
)
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.batch_invariant_quant import (
    use_flashinfer_bi_quantizers,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import (
    get_exec,
    get_platform,
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_device_capability,
    is_cpu,
    is_flashinfer_available,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_sail,
    is_xpu,
    print_warning_once,
    round_up,
    use_intel_amx_backend,
)
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.common import get_bool_env_var

# Serialized MXFP4 scales use raw UE8M0 bytes. Keep fresh parameters valid for
# post-load transforms and dummy initialization; 127 is the neutral scale (1.0).
_UE8M0_ONE = 127

_CUTEDSL_MXFP4_ONLINE_UPDATE_ERROR = (
    "Online weight updates are not supported with "
    "--moe-runner-backend flashinfer_cutedsl on MXFP4 experts: expert scales "
    "are converted to MMA layout in place and cannot be restored before "
    "partial updates. Restart with another --moe-runner-backend for online "
    "weight updates."
)


@lru_cache(maxsize=1)
def _is_sm107_supported() -> bool:
    return get_device_capability() == (10, 7)


def _get_cpu_mxfp4_quant_method() -> CPUQuantMethod:
    return (
        CPUQuantMethod.MXFP4_W4A8_INT8
        if envs.SGLANG_ENABLE_CPU_MXFP4_W4A8.get()
        else CPUQuantMethod.MXFP4_W4A16
    )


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

    # The deterministic mode runs FlashInfer's batch-invariant kernel (fp32 too).
    batch_invariant = use_flashinfer_bi_quantizers(x.device)
    if prepared is not None:
        prepared_packed_topk, x_quant, x_scale = prepared
        x_scale = x_scale.view(torch.float8_e4m3fn)
    # FlashInfer handles SM107 inputs unless K3 reaches this fallback with an
    # exact-width FP32 tensor, which its quantizer rejects. Use SGLang's compatible
    # MXFP8/UE8M0 quantizer for that case; padded inputs still need alignment.
    elif (
        x.shape[-1] != hidden_size
        or (_is_sm107_supported() and x.dtype != torch.float32)
        or batch_invariant
    ):
        from sglang.srt.layers.quantization.fp8_utils import (
            flashinfer_mxfp8_quantize,
        )

        prepared_packed_topk = None
        x_quant, x_scale = flashinfer_mxfp8_quantize(
            x, False, alignment=hidden_size, batch_invariant=batch_invariant
        )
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


def _aiter_env_flag(name: str) -> bool:
    """Read an AITER on/off env var the way AITER does: only "1" is on.

    get_bool_env_var also accepts "true", which AITER reads as off. Parsing these
    differently makes SGLang pick a weight layout for a route AITER does not run.
    """
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        print_warning_once(
            f"{name}={value!r} is treated as off: AITER only enables it for '1'."
        )
    return value == "1"


def _aiter_situ_uses_a8w4() -> bool:
    """Match AITER's SiTU activation-mode precedence: A8W4 wins over A4W4, and
    gfx1250 overrides it with fp4 activations."""
    return is_gfx95_supported() and _aiter_env_flag("AITER_SITUV2_A8W4")


def _aiter_situ_uses_a4w4() -> bool:
    """Whether AITER's SiTUv2 route takes fp4 activations (A4W4); A8W4 wins."""
    return not _aiter_env_flag("AITER_SITUV2_A8W4") and _aiter_env_flag(
        "AITER_SITUV2_A4W4"
    )


def _aiter_situ_uses_gu_interleaved_weights() -> bool:
    """Whether AITER's SiTUv2 route reads w13 gate/up-interleaved.

    Only gfx95's A8W4 does. A16W4 (the default) and A4W4 read the separated
    layout. gfx942's A8W4 also reads separated gate/up, but requires also a
    relayout (shuffle_{weight,scale}_a8w4_gfx942) that SGLang doesn't apply.
    """
    return _aiter_situ_uses_a8w4()


def aiter_situ_weight_layout() -> str:
    """Name the layout the native and Quark MXFP4 methods pack SiTU experts in.

    A16W4 and A4W4 both separate gate/up, but Quark's scales are 2-D for A16W4
    and 3-D for A4W4.
    """
    if _aiter_situ_uses_gu_interleaved_weights():
        return "gate_up_interleaved"
    return "separated_a4w4" if _aiter_situ_uses_a4w4() else "separated_a16w4"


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
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmGenMxfp4MoeQuantInfo,
    )
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_is_cpu = is_cpu()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_sail = is_sail()
_use_aiter = use_aiter()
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


def quantize_to_mxfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    *lead, k = weight.shape
    blocks = weight.float().reshape(-1, k // 32, 32)
    m, exp = torch.frexp(blocks.abs().amax(dim=-1).clamp(min=1e-30) / 6.0)
    exp = torch.where(m == 0.5, exp - 1, exp)
    mag = torch.ldexp(blocks.abs(), -exp.unsqueeze(-1))
    code = (mag > 0.25).to(torch.uint8) + (mag >= 0.75) + (mag > 1.25) + (mag >= 1.75)
    code = code + (mag > 2.5) + (mag >= 3.5) + (mag > 5.0)
    code |= ((blocks < 0) & (code != 0)).to(torch.uint8) << 3
    nib = code.reshape(-1, k // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).reshape(*lead, k // 2)
    return packed, (exp + _UE8M0_ONE).to(torch.uint8).reshape(*lead, k // 32)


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


def _moe_runner_config(layer: torch.nn.Module, method=None):
    return getattr(layer, "moe_runner_config", None) or getattr(
        method, "moe_runner_config", None
    )


def _w13_rows(layer: torch.nn.Module, intermediate_size: int, method=None) -> int:
    config = _moe_runner_config(layer, method)
    return (2 if getattr(config, "is_gated", True) else 1) * intermediate_size


class Mxfp4Config(QuantizationConfig):
    def __init__(
        self,
        ignored_layers: Optional[list[str]] = None,
        is_checkpoint_mxfp4_serialized: bool = False,
        fp8_channelwise_layers: Optional[list[str]] = None,
        packed_modules_mapping: Optional[dict[str, list[str]]] = None,
    ):
        super().__init__()
        if packed_modules_mapping is not None:
            self.update_packed_modules_mapping(packed_modules_mapping)
        self.is_checkpoint_mxfp4_serialized = is_checkpoint_mxfp4_serialized
        self.ignored_layers = ignored_layers
        self.fp8_channelwise_layers = fp8_channelwise_layers

    @classmethod
    def from_config(cls, config):

        quant_method = cls.get_from_keys(config, ["quant_method"])
        is_checkpoint_mxfp4_serialized = "mxfp4" in quant_method

        if _is_hip:
            if is_gfx95_supported():
                return cls(
                    is_checkpoint_mxfp4_serialized=is_checkpoint_mxfp4_serialized
                )
            else:
                platform = torch.cuda.get_device_properties(0).gcnArchName
                raise ValueError(
                    f"Current platform {platform} not support mxfp4 computation"
                )

        if _is_sail:
            from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
                make_mixed_mxfp4_config,
            )

            return make_mixed_mxfp4_config(cls, config, is_checkpoint_mxfp4_serialized)
        return cls(is_checkpoint_mxfp4_serialized=is_checkpoint_mxfp4_serialized)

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

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:

        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        if _is_sail:
            from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
                resolve_mixed_mxfp4_method,
            )

            return resolve_mixed_mxfp4_method(self, layer, prefix)

        # fp8 channelwise
        if self.fp8_channelwise_layers and is_layer_skipped(
            prefix=prefix,
            ignored_layers=self.fp8_channelwise_layers,
            fused_mapping=self.packed_modules_mapping,
        ):
            from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config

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
            elif _is_hip:
                return UnquantizedLinearMethod()
            else:
                raise NotImplementedError
        elif isinstance(layer, FusedMoE):
            if self.is_checkpoint_mxfp4_serialized:
                return Mxfp4MoEMethod(prefix=prefix)
            elif _is_hip:
                return Mxfp4DynamicQuantMoEMethod()
            else:
                return Mxfp4OnlineMoEMethod(prefix=prefix)
        else:
            if self.is_checkpoint_mxfp4_serialized:
                raise NotImplementedError("Mxfp4 attention layer is not implemented")
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


class Mxfp4MoEMethod(FusedMoEMethodBase):
    # Keep optional backends off for tests that construct methods via __new__.
    use_deepgemm_mxfp4_w4a16_valu = False
    use_deepgemm_mxfp4_w4a16_mma = False
    # The padded expert width create_weights allocated; None when the method
    # is built without it.
    intermediate_size_per_partition: Optional[int] = None
    use_prims_ts: bool = False
    use_hpc_ops: bool = False
    use_cutedsl: bool = False
    use_flashinfer_batch_invariant: bool = False
    _bi_state = None
    _bi_mode: Optional[str] = None

    def __init__(
        self,
        prefix: str,
    ):
        super().__init__()

        self.prefix = prefix
        self.with_bias = False
        self.use_flashinfer = get_moe_runner_backend().is_flashinfer_mxfp4()
        self.use_marlin = get_moe_runner_backend().is_marlin()
        self.use_cutedsl = get_moe_runner_backend().is_flashinfer_cutedsl()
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
        # The DeepGEMM runner serves SAIL too (FP4xFF4, plus the BF16xFP4
        # W4A16 modes), and SAIL resolves `auto` to DeepGEMM, so ask the same
        # predicate create_moe_runner uses instead of the backend flag alone.
        self.use_deep_gemm = (
            get_moe_runner_backend().is_deep_gemm()
            or self.is_sail_deepgemm_moe_runner_backend_enabled()
        )
        self.use_prims_ts = get_moe_runner_backend().is_flashinfer_prims_ts()
        self.use_hpc_ops = get_moe_runner_backend().is_hpc_ops()
        self.use_flashinfer_batch_invariant = (
            get_moe_runner_backend().is_flashinfer_batch_invariant()
        )
        self._bi_state = None
        self._bi_mode = None
        # MegaMoE calls DeepGEMM directly instead of going through the selected
        # MoE runner, so it needs the same unpadded checkpoint layout and
        # DeepGEMM scale preparation even when the runner is flashinfer_mxfp4.
        self.use_mega_moe = get_moe_a2a_backend().is_megamoe()
        # MXFP4 Marlin and CuTe-DSL sum routes without applying an output scale,
        # and neither FlashInfer MXFP4 runner applies one, so top-k folds the
        # factor in. MegaMoE scales in its own gate.
        self.fuse_routed_scaling_factor_in_topk = (
            self.use_marlin
            or self.use_cutedsl
            or (self.use_flashinfer and not self.use_mega_moe)
        )
        (
            self.use_deepgemm_mxfp4_w4a16_valu,
            self.use_deepgemm_mxfp4_w4a16_mma,
        ) = self._sail_w4a16_modes()
        self.flashinfer_mxfp4_moe_precision = (
            get_exec().moe.flashinfer_mxfp4_moe_precision
        )
        self._use_sm90_humming = False
        self._use_swiglu_step = False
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
    def _sail_w4a16_modes() -> Tuple[bool, bool]:
        """The W4A16 modes this platform resolved; both stay off elsewhere."""
        if not _is_sail:
            return False, False
        from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
            resolved_w4a16_modes,
        )

        return resolved_w4a16_modes()

    @staticmethod
    def is_sail_deepgemm_moe_runner_backend_enabled() -> bool:
        """Only select SAIL FP4xFP4; the NVIDIA W4A8 backend is left unchanged."""
        if not _is_sail:
            return False
        from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
            deepgemm_moe_runner_backend_enabled,
        )

        return deepgemm_moe_runner_backend_enabled()

    @property
    def use_deep_gemm_w4a8(self) -> bool:
        """NVIDIA's W4A8 (FP8 x FP4) recipe: DeepGEMM rewrites the MXFP4
        scales into its SM100 TMA layout and reads the checkpoint shapes as is.
        SAIL's FP4xFF4 GEMM takes the checkpoint layout straight from the
        loader instead."""
        return self.use_deep_gemm and not _is_sail

    def _resolve_flashinfer_bi_mode_and_reason(
        self,
        moe_runner_config: MoeRunnerConfig,
        *,
        with_bias: bool,
        device: Optional[torch.device],
    ) -> Tuple[str, Optional[str]]:
        from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
            flashinfer_bi_layer_unsupported_reason,
        )

        if self.flashinfer_mxfp4_moe_precision == "bf16":
            return "mxfp4_mxfp8", "MXFP4 x BF16 (W4A16) requires FlashInfer >= 0.7.9"
        bi_mode = (
            "mxfp4" if self.flashinfer_mxfp4_moe_precision == "fp4" else "mxfp4_mxfp8"
        )
        reason = flashinfer_bi_layer_unsupported_reason(
            moe_runner_config=moe_runner_config,
            mode=bi_mode,
            with_bias=with_bias,
            device=device,
        )
        return bi_mode, reason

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
        self.num_experts = num_experts
        weight_dtype = torch.uint8
        scale_dtype = torch.uint8
        self.with_bias = with_bias
        if self.use_deepgemm_mxfp4_w4a16_mma and with_bias:
            raise ValueError("SAIL MXFP4 W4A16 MMA does not support expert bias.")
        if self.use_flashinfer_batch_invariant:
            from sglang.srt.layers.moe.utils import is_moe_runner_backend_explicit

            self._bi_mode, bi_reason = self._resolve_flashinfer_bi_mode_and_reason(
                layer.moe_runner_config,
                with_bias=with_bias,
                device=torch.device(torch.get_default_device()),
            )
            if bi_reason is not None:
                if is_moe_runner_backend_explicit(
                    MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
                ):
                    raise ValueError(
                        "--moe-runner-backend flashinfer_batch_invariant cannot serve "
                        f"this MXFP4 MoE layer: {bi_reason}"
                    )
                from sglang.srt.utils.log_utils import print_warning_once

                print_warning_once(
                    "FlashInfer batch-invariant MoE does not support this MXFP4 "
                    f"layer ({bi_reason}); falling back to the triton MoE runner."
                )
                self.use_flashinfer_batch_invariant = False
        mxfp4_block = 32
        # The bf16-dequant fallback (Triton runner) pads the intermediate to 64,
        # which also covers gpt_oss.py's whole-block intermediate sharding.
        dequant_padding_alignment = 64

        # pad the intermediate size to be a multiple of 2 * mxfp4_block
        # for to hold non-uniform sharded tensor as well as swizzling
        intermediate_size_per_partition_after_pad = intermediate_size_per_partition
        if (self.use_marlin and not self.use_mega_moe) or (
            self.use_deepgemm_mxfp4_w4a16_valu
        ):
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, 128
            )
            hidden_size = round_up(hidden_size, 256)
            self.hidden_pad = hidden_size - layer.hidden_size
            self.intermediate_pad = (
                intermediate_size_per_partition_after_pad
                - layer.intermediate_size_per_partition
            )
        elif self.use_deepgemm_mxfp4_w4a16_mma:
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, 64
            )
            hidden_size = round_up(hidden_size, 64)
            self.hidden_pad = hidden_size - layer.hidden_size
            self.intermediate_pad = (
                intermediate_size_per_partition_after_pad
                - layer.intermediate_size_per_partition
            )
        elif (
            self.use_deep_gemm
            or self.use_mega_moe
            or self.use_prims_ts
            or self.use_hpc_ops
            or self.use_cutedsl
            or self.use_flashinfer_batch_invariant
        ):
            # Every DeepGEMM flavor, FlashInfer PRIMS-TS, FlashInfer BI, and
            # HPC-Ops SM120 consume the checkpoint layout directly (packed e2m1
            # K-major + ue8m0 g32 scales); SAIL's grouped GEMM is the "nopad"
            # variant, so padding here would shift its N and K.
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
            # tensor into the buffer's ``[:dim1, :dim2]`` slice. Padding each
            # half to 128 here would push the gate/up boundary, so HF's "up"
            # rows would land in the buffer's "gate" half and vice versa.
            # So the buffer is padded only to the mxfp4 block (below) and the
            # architecture-specific CUTLASS post-load processor rebuilds the
            # 128-aligned buffer after the load completes.
            self._padded_intermediate = round_up(intermediate_size_per_partition, 128)
            self._padded_hidden = round_up(hidden_size, 128)
            # `hidden_size` here may ALREADY be FusedMoE's rounded value (GPT-OSS
            # 2880 -> 3072). Remember the checkpoint's K so the post-load
            # processor can exclude the never-written tail from Humming's
            # per-expert scale range.
            self._unpadded_hidden = getattr(layer, "hidden_size_unpadded", hidden_size)
            # create_weights below aligns only to the mxfp4 block: gpt_oss.py
            # shards by whole blocks, so a rank's slice can exceed
            # intermediate_size / tp (736 vs 720 at tp=4). The extra rows have zero
            # weights and bias and trail the interleaved pairs.
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, mxfp4_block
            )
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
        else:
            # A CPU rank's slice is whole mxfp4 blocks too: gpt_oss.py cuts it that
            # way, and FusedMoE's loader takes its CPU windows from this buffer.
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, mxfp4_block
            )

        self.intermediate_size_per_partition = intermediate_size_per_partition_after_pad

        self.hidden_size = hidden_size
        if self.use_mega_moe and getattr(layer, "_has_host_backed_weights", False):
            raise ValueError(
                "Host-backed MXFP4 experts "
                f"(rank={getattr(layer, 'moe_ep_rank', None)}, "
                f"layer={getattr(layer, 'layer_id', None)}) cannot be combined "
                "with --moe-a2a-backend megamoe."
            )
        # Fused gate_up_proj (column parallel)
        w13_shape = (
            layer.num_local_experts,
            _w13_rows(layer, intermediate_size_per_partition_after_pad, self),
            hidden_size // 2,
        )
        w13_weight = torch.nn.Parameter(
            (
                allocate_host_backed_weight(
                    layer, "w13_weight", w13_shape, dtype=weight_dtype, zero=True
                )
                if getattr(layer, "_has_host_backed_weights", False)
                else torch.zeros(*w13_shape, dtype=weight_dtype)
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.full(
                (
                    layer.num_local_experts,
                    _w13_rows(layer, intermediate_size_per_partition_after_pad, self),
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

        create_bias = (
            with_bias or not _is_hip
        ) and not self.use_deepgemm_mxfp4_w4a16_mma
        if create_bias:
            w13_weight_bias = torch.nn.Parameter(
                torch.zeros(
                    layer.num_local_experts,
                    _w13_rows(layer, intermediate_size_per_partition_after_pad, self),
                    dtype=torch.bfloat16,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_bias", w13_weight_bias)
            set_weight_attrs(w13_weight_bias, extra_weight_attrs)

        # down_proj (row parallel)
        w2_shape = (
            layer.num_local_experts,
            hidden_size,
            intermediate_size_per_partition_after_pad // 2,
        )
        w2_weight = torch.nn.Parameter(
            (
                allocate_host_backed_weight(
                    layer, "w2_weight", w2_shape, dtype=weight_dtype, zero=True
                )
                if getattr(layer, "_has_host_backed_weights", False)
                else torch.zeros(*w2_shape, dtype=weight_dtype)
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

        create_bias = (
            with_bias or not _is_hip
        ) and not self.use_deepgemm_mxfp4_w4a16_mma
        if create_bias:
            w2_weight_bias = torch.nn.Parameter(
                torch.zeros(layer.num_local_experts, hidden_size, dtype=torch.bfloat16),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_bias", w2_weight_bias)
            set_weight_attrs(w2_weight_bias, extra_weight_attrs)

        if self.use_mega_moe:
            # lazy: mega_moe imports dsv4 JIT ops and breaks quantization -> moe import order
            from sglang.srt.layers.moe.mega_moe import MEGA_MOE_ONLINE_UPDATE_ERROR

            layer._derived_weight_cache_error = MEGA_MOE_ONLINE_UPDATE_ERROR
        elif self.use_prims_ts:
            from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts import (
                PRIMS_TS_ONLINE_UPDATE_ERROR,
            )

            layer.register_buffer(
                "prims_ts_output_scales",
                torch.ones(
                    layer.num_local_experts,
                    dtype=torch.float32,
                    device=w13_weight.device,
                ),
                persistent=False,
            )
            layer._derived_weight_cache_error = PRIMS_TS_ONLINE_UPDATE_ERROR
        elif self.use_cutedsl:
            layer._derived_weight_cache_error = _CUTEDSL_MXFP4_ONLINE_UPDATE_ERROR

    def _stages_deepgemm_scales(self) -> bool:
        return bool(self.use_deep_gemm_w4a8 and not self.use_mega_moe)

    def _mxfp4_gate_up_interleaved(self) -> bool:
        # Standard MXFP4 checkpoints store [gate; up] halves even when
        # MoeRunnerConfig keeps the default gate_up_interleaved=True flag;
        # match the Marlin / SM120 Cutlass loader convention.
        cfg = self.moe_runner_config
        return cfg.gemm1_alpha is not None and cfg.gate_up_interleaved

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        if self._bi_state is not None:
            self._bi_state.restore_before_loading(
                layer,
                self.moe_runner_config,
                gate_up_interleaved=self._mxfp4_gate_up_interleaved(),
            )
            return
        if not self._stages_deepgemm_scales():
            return
        from sglang.srt.layers.quantization.fp8_utils import stage_deepgemm_ue8m0_scale

        for p in ("w13", "w2"):
            w = getattr(layer, f"{p}_weight")
            sh = (*w.shape[:2], w.shape[2] // 16)
            stage_deepgemm_ue8m0_scale(layer, f"{p}_weight_scale", sh)
            if w.data.dtype == torch.int8:
                w.data = w.data.view(torch.uint8)

    def maybe_restore_flashinfer_bi_w13_for_load(
        self,
        layer: torch.nn.Module,
        param: torch.nn.Parameter,
    ) -> None:
        if self._bi_state is not None:
            self._bi_state.maybe_restore_for_param_load(
                layer,
                param,
                self.moe_runner_config,
                gate_up_interleaved=self._mxfp4_gate_up_interleaved(),
            )

    def _process_weights_for_hpc_ops_sm120(self, layer):
        """Lay MXFP4 experts out for HPC-Ops ``fuse_moe_mxfp8`` on SM120 (W4A8)."""
        from sglang.srt.layers.moe.moe_runner.hpc_ops import (
            check_hpc_sm120_moe_shape,
            has_hpc_ops_sm120_moe,
            is_hpc_ops_sm120,
            prepare_mx_moe_layer_for_hpc_sm120,
        )

        if not is_hpc_ops_sm120() or not has_hpc_ops_sm120_moe():
            raise ValueError(
                "--moe-runner-backend hpc_ops with MXFP4 experts requires "
                "SM120 and HPC-Ops fuse_moe_mxfp8."
            )
        if self.with_bias:
            raise ValueError(
                "The hpc_ops SM120 MoE kernel does not support expert bias; "
                "use another --moe-runner-backend for this MXFP4 model."
            )
        check_hpc_sm120_moe_shape(
            int(layer.w2_weight.shape[1]),
            int(layer.w13_weight.shape[1] // 2),
            layer.num_local_experts,
        )
        w13, w2, s13, s2 = prepare_mx_moe_layer_for_hpc_sm120(
            layer.w13_weight.data.view(torch.uint8),
            layer.w2_weight.data.view(torch.uint8),
            layer.w13_weight_scale.data.view(torch.uint8),
            layer.w2_weight_scale.data.view(torch.uint8),
        )
        layer.w13_weight = Parameter(w13, requires_grad=False)
        layer.w2_weight = Parameter(w2, requires_grad=False)
        layer.w13_weight_scale = Parameter(s13, requires_grad=False)
        layer.w2_weight_scale = Parameter(s2, requires_grad=False)
        layer._mxfp4_backend = "hpc_ops_sm120"

    def process_weights_after_loading(self, layer, *, dummy_weights: bool = False):
        if get_moe_a2a_backend().is_mori() and hasattr(layer, "dispatcher"):
            # Resolve MORI dtype overrides and build the EPv2 op before KV cache
            # sizing. No weight_dtype keeps bf16 dispatch, the validated default here.
            layer.dispatcher.set_quant_config({})

        if self._bi_state is not None:
            self._bi_state.prepare_after_loading(
                layer,
                self.moe_runner_config,
                gate_up_interleaved=self._mxfp4_gate_up_interleaved(),
            )
            return

        if self.use_hpc_ops:
            self._process_weights_for_hpc_ops_sm120(layer)
            return

        if self.use_deepgemm_mxfp4_w4a16_mma:
            from sglang.kernels.ops.quantization.sail_mxfp4 import (
                preprocess_mxfp4_w4a16_mma_scales,
            )

            for weight_name in ("w13_weight", "w2_weight"):
                weight = getattr(layer, weight_name)
                if weight.dtype != torch.uint8 or weight.ndim != 3:
                    raise ValueError(
                        f"W4A16 MMA requires direct uint8 3-D weights: {weight_name}."
                    )
            for scale_name in ("w13_weight_scale", "w2_weight_scale"):
                scale = getattr(layer, scale_name)
                setattr(
                    layer,
                    scale_name,
                    Parameter(
                        preprocess_mxfp4_w4a16_mma_scales(scale), requires_grad=False
                    ),
                )
            del scale, weight
            layer._mxfp4_backend = "deep_gemm"
            torch.cuda.empty_cache()
            return

        if (self.use_marlin and not self.use_mega_moe) or (
            self.use_deepgemm_mxfp4_w4a16_valu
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
            if self.use_marlin and not self.use_deepgemm_mxfp4_w4a16_valu:
                # Drop bias placeholders when unrequested or all zero so Marlin/Humming skip bias ops.
                for bias_name in ("w13_weight_bias", "w2_weight_bias"):
                    bias = getattr(layer, bias_name, None)
                    if bias is not None and (
                        not self.with_bias or not bias.any().item()
                    ):
                        delattr(layer, bias_name)

                if get_platform().is_sm90:
                    from sglang.srt.layers.quantization.mxfp4_humming_sm90_moe import (
                        is_humming_mxfp4_sm90_supported,
                        prepare_mxfp4_layer_for_humming,
                    )

                    if is_humming_mxfp4_sm90_supported(layer, self):
                        prepare_mxfp4_layer_for_humming(
                            layer,
                            self.hidden_size,
                            self.intermediate_size_per_partition,
                        )
                        return
            if not check_moe_marlin_supports_layer(
                layer,
                32,
                allow_tile_padding=True,
                has_w13_bias=True,
                # Only a dummy load, which wrote no checkpoint shard, is
                # described by the padded width; a real load checks its width.
                padded_intermediate_size=(
                    self.intermediate_size_per_partition if dummy_weights else None
                ),
            ):
                raise RuntimeError(
                    "Current MXFP4 MoE layer is not supported by Marlin."
                )

            if self.moe_runner_config.gemm1_alpha is not None and getattr(
                self.moe_runner_config, "gate_up_interleaved", True
            ):
                deinterleave_moe_mxfp4_w13_for_marlin(layer)
            prepare_moe_mxfp4_layer_for_marlin(layer)
            if self.use_deepgemm_mxfp4_w4a16_valu:
                # Preserve the E8M0 bit pattern: uint8 scales mark DeepGEMM's
                # MXFP4/E2M1 path.
                for scale_name in ("w13_weight_scale", "w2_weight_scale"):
                    scale = getattr(layer, scale_name)
                    setattr(
                        layer,
                        scale_name,
                        Parameter(scale.view(torch.uint8), requires_grad=False),
                    )
                del scale
                # Release the load/repack caches before KV-cache capacity is measured.
                torch.cuda.empty_cache()
            layer._mxfp4_backend = "marlin"
            return

        if self.use_prims_ts and not self.use_mega_moe:
            from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts import (
                PRIMS_TS_ONLINE_UPDATE_ERROR,
                shuffle_mxfp4_moe_weights_for_prims_ts,
            )

            shuffle_mxfp4_moe_weights_for_prims_ts(layer)
            device = layer.w13_weight.device
            scales = getattr(layer, "prims_ts_output_scales", None)
            if (
                isinstance(scales, torch.Tensor)
                and scales.shape == (layer.num_local_experts,)
                and scales.dtype == torch.float32
                and scales.device == device
            ):
                scales.fill_(1.0)
            else:
                scales = torch.ones(
                    layer.num_local_experts,
                    dtype=torch.float32,
                    device=device,
                )
                if isinstance(layer, torch.nn.Module):
                    layer.register_buffer(
                        "prims_ts_output_scales", scales, persistent=False
                    )
                else:
                    layer.prims_ts_output_scales = scales
            layer._derived_weight_cache_error = PRIMS_TS_ONLINE_UPDATE_ERROR
            layer._mxfp4_backend = "flashinfer_prims_ts"
            return

        if self.use_cutedsl and not self.use_mega_moe:
            from flashinfer.cute_dsl.utils import convert_row_major_sf_to_mma_layout

            for weight_name, scale_name in (
                ("w13_weight", "w13_weight_scale"),
                ("w2_weight", "w2_weight_scale"),
            ):
                w = getattr(layer, weight_name)
                s = getattr(layer, scale_name)
                num_experts, rows, packed_cols = w.shape
                cols = packed_cols * 2
                if rows % 128 != 0 or cols % 128 != 0:
                    raise ValueError(
                        f"MXFP4 CuTe-DSL W4A8 requires weight rows ({rows}) and "
                        f"cols ({cols}) to be multiples of 128."
                    )
                mma = convert_row_major_sf_to_mma_layout(
                    s.data.view(torch.uint8),
                    m=rows,
                    k=cols,
                    num_groups=num_experts,
                    sf_vec_size=32,
                )
                # Keep the MMA view's exact strides.
                setattr(layer, scale_name, Parameter(mma, requires_grad=False))
            layer._derived_weight_cache_error = _CUTEDSL_MXFP4_ONLINE_UPDATE_ERROR
            layer._mxfp4_backend = "flashinfer_cutedsl"
            return

        if self.use_deep_gemm_w4a8 or self.use_mega_moe:
            if self.use_mega_moe and getattr(layer, "_has_host_backed_weights", False):
                raise ValueError(
                    "Host-backed MXFP4 experts "
                    f"(rank={getattr(layer, 'moe_ep_rank', None)}, "
                    f"layer={getattr(layer, 'layer_id', None)}) cannot be combined "
                    "with --moe-a2a-backend megamoe."
                )
            from sglang.srt.layers.quantization.fp8_utils import (
                repack_deepgemm_ue8m0_scale,
            )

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

                def _transform(s_u8: torch.Tensor, k: int = weight.shape[2] * 2):
                    from deep_gemm import transform_sf_into_required_layout

                    f32 = s_u8.view(torch.float8_e8m0fnu).to(torch.float32)
                    kw = dict(mn=s_u8.shape[1], k=k, recipe=(1, 32))
                    kw |= dict(num_groups=s_u8.shape[0], disable_ue8m0_cast=False)
                    return transform_sf_into_required_layout(f32, **kw)

                repack_deepgemm_ue8m0_scale(layer, scale_name, _transform)
            if self.use_mega_moe:
                # MegaMoE consumes the same transformed sf, plus its own
                # interleaved/UTCCP weight layout. K3 and Ergo route EVERY batch
                # through mega (the megamoe backend has no a2a fallback), so
                # the contig-layout originals are dead weight — repoint the
                # params at the mega tensors to reclaim ~1.9GB/layer/rank
                # (keeping both layouts OOMs: 92 layers double the experts).
                # lazy: deep_gemm is an optional CUDA extension
                from deep_gemm import transform_weights_for_mega_moe

                from sglang.srt.layers.moe.mega_moe import (
                    MEGA_MOE_ONLINE_UPDATE_ERROR,
                    _is_mega_moe_localization_enabled,
                    _mega_moe_ep_rank,
                    _mega_moe_mma_type,
                    check_mega_moe_shapes,
                    is_mega_moe_relu2,
                )

                mma_type = _mega_moe_mma_type(layer)
                relu2 = is_mega_moe_relu2(_moe_runner_config(layer, self))
                if relu2 and mma_type != "fp8xfp4":
                    raise ValueError(
                        "DeepGEMM ReLU2 MegaMoE requires mma_type='fp8xfp4'; "
                        f"got {mma_type!r} (disable --enable-w4a4-mxfp4-megamoe, "
                        f"ep_rank={_mega_moe_ep_rank(layer)})."
                    )
                check_mega_moe_shapes(
                    hidden=layer.w13_weight.shape[2] * 2,
                    intermediate=layer.w13_weight.shape[1] // (1 if relu2 else 2),
                    mma_type=mma_type,
                    relu2=relu2,
                )
                transform_kwargs = {"mma_type": mma_type}
                if relu2:
                    transform_kwargs["activation"] = "relu2"
                l1_pair, l2_pair = transform_weights_for_mega_moe(
                    (layer.w13_weight.data, layer.w13_weight_scale.data),
                    (layer.w2_weight.data, layer.w2_weight_scale.data),
                    **transform_kwargs,
                )
                w13, w2 = l1_pair[0], l2_pair[0]
                if relu2 and _is_mega_moe_localization_enabled():
                    # lazy: deep_gemm is an optional CUDA extension
                    import deep_gemm

                    l1_pair = (deep_gemm.localize(w13), l1_pair[1])
                    l2_pair = (deep_gemm.localize(w2), l2_pair[1])
                    w13, w2 = l1_pair[0].transpose(0, 1), l2_pair[0].transpose(0, 1)
                    layer._mega_moe_weights_localized = True
                layer._derived_weight_cache_error = MEGA_MOE_ONLINE_UPDATE_ERROR
                layer.mega_l1_weights = l1_pair
                layer.mega_l2_weights = l2_pair
                layer.w13_weight.data = w13
                layer.w13_weight_scale.data = l1_pair[1]
                layer.w2_weight.data = w2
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
            # Per-expert buffers are local (create_weights receives num_local_experts).
            E = layer.num_local_experts
            runner_config = _moe_runner_config(layer, self)
            _alpha = getattr(runner_config, "gemm1_alpha", None) or 1.702
            _limit = getattr(runner_config, "gemm1_clamp_limit", None) or 7.0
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
            sf_block_size = 32  # mxfp4 block size

            assert (
                layer.w13_weight.dim() == 3
                and layer.w13_weight.shape[0] == E
                and layer.w13_weight.shape[1]
                == _w13_rows(layer, self.intermediate_size_per_partition, self)
                and layer.w13_weight.shape[2] == self.hidden_size // 2
            )
            assert (
                layer.w13_weight_scale.dim() == 3
                and layer.w13_weight_scale.shape[0] == E
                and layer.w13_weight_scale.shape[1]
                == _w13_rows(layer, self.intermediate_size_per_partition, self)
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
                == _w13_rows(layer, self.intermediate_size_per_partition, self)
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

            if not getattr(runner_config, "is_gated", True):
                pass  # One projection per row: no gate/up pairs to reorder.
            elif getattr(runner_config, "gate_up_interleaved", True):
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
                    _w13_rows(layer, self.intermediate_size_per_partition, self),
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
            from sglang.srt.layers.moe.moe_runner.cuda_moe_sm100 import (
                cuda_mxfp4_decode_moe_supported,
                cuda_mxfp4_prefill_moe_supported,
            )
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                reserve_trtllm_moe_workspace,
            )

            is_gated = getattr(runner_config, "is_gated", True)
            padded_inter = layer.w13_weight.shape[1] // 2  # after the 128 padding
            layer.use_cuda_mxfp4_decode_moe = (
                is_gated
                and cuda_mxfp4_decode_moe_supported(
                    layer,
                    "situ",
                    padded_inter,
                    self.hidden_size,
                    self.with_bias,
                    self.flashinfer_mxfp4_moe_precision,
                )
            )
            layer.use_cuda_mxfp4_prefill_moe = (
                is_gated
                and cuda_mxfp4_prefill_moe_supported(
                    layer,
                    "situ",
                    padded_inter,
                    self.hidden_size,
                    self.with_bias,
                    self.flashinfer_mxfp4_moe_precision,
                )
            )
            if not layer.use_cuda_mxfp4_prefill_moe:
                reserve_trtllm_moe_workspace(
                    layer=layer,
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_size_per_partition,
                    quant_mode=(
                        "mxfp4_mxfp8"
                        if self.flashinfer_mxfp4_moe_precision == "default"
                        else "mxfp4_bf16"
                    ),
                    weight_scale_1=layer.w13_weight_scale,
                    weight_scale_2=layer.w2_weight_scale,
                )
            return
        if self.use_aiter_moe:
            if getattr(layer, "w13_weight_bias", None) is not None:
                layer.w13_weight_bias.data = layer.w13_weight_bias.data.to(
                    torch.float32
                )
            if getattr(layer, "w2_weight_bias", None) is not None:
                layer.w2_weight_bias.data = layer.w2_weight_bias.data.to(torch.float32)

            if not getattr(layer.moe_runner_config, "is_gated", True):
                self._shuffle_aiter_non_gated_weights(layer)
                return

            e, n, k = layer.w13_weight.shape
            gate_up_interleaved = getattr(
                layer.moe_runner_config, "gate_up_interleaved", True
            )

            if is_gfx1250_supported():
                # The Triton runner's rule: only GPT-OSS experts keep a checkpoint's
                # interleaved rows. The others load w1 and w3 into halves, whatever
                # the flag says; for SiTU gemm1_alpha is its beta.
                config = layer.moe_runner_config
                gpt_oss = config.activation == "silu" and config.gemm1_alpha is not None
                self._shuffle_aiter_gfx1250_weights(
                    layer, gate_up_interleaved and gpt_oss
                )
                return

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

            # AITER selects the activation dtype at runtime. Only A8W4 (gfx95)
            # reads the preshuffled GU-interleaved layout. A16W4 and A4W4 read the
            # separated layout; feeding either one the GU-interleaved layout makes
            # real-checkpoint MoE outputs nearly orthogonal.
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

            # Both branches above preshuffle the weights (gate/up-interleaved or
            # separated). Tag the Parameter so apply() can carry the metadata
            # across .view(float4_e2m1fn_x2) and aiter's fused_moe selects the
            # preshuffle_on kernel family.
            layer.w13_weight.is_shuffled = True
            layer.w2_weight.is_shuffled = True
            # A8W4 (gfx950) reads w13 GU-interleaved; tag it so apply() passes INTERLEAVE.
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
            quant_method = _get_cpu_mxfp4_quant_method()
            _amx_process_weight_after_loading(
                layer,
                ["w13_weight", "w13_weight_scale"],
                None,
                quant_method,
            )
            _amx_process_weight_after_loading(
                layer,
                ["w2_weight", "w2_weight_scale"],
                None,
                quant_method,
            )
            if use_intel_amx_backend(layer):
                layer.cpu_mxfp4_quant_method = int(quant_method)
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
            # Crucially there is no bf16 upcast of the weights -- the whole
            # point of MXFP4 on XPU.
            #
            # The bias is the one operand whose dtype does not already match: the
            # Xe2 grouped GEMMs accumulate it in fp32 and take an [E, N] fp32
            # operand, while create_weights() allocates it bf16. Promote it here,
            # once, instead of leaving it to the launcher -- which had no choice
            # but to cast on every forward, and at gpt-oss-120b decode (tp=4,
            # E=128, I_p=736) that pair of casts was ~21 us of device time per
            # fused_experts call, 72 of the 73 elementwise-copy launches per
            # decode step. The aiter and CPU-AMX branches above already do this;
            # XPU was the outlier. bf16 -> fp32 is exactly representable, so the
            # promotion is bit-identical to the per-forward cast it replaces.
            #
            # Cost is 2 extra bytes per bias element, all of it weights: at the
            # shapes above, [128, 1472] + [128, 2880] = 557k elements, so 1.06
            # MiB per layer and ~38 MiB per rank across 36 layers.
            for bias_name in ("w13_weight_bias", "w2_weight_bias"):
                bias = getattr(layer, bias_name, None)
                if bias is not None and bias.dtype != torch.float32:
                    # Rebind .data in place (as the aiter branch does) so the
                    # Parameter keeps its weight_loader attrs: online updates
                    # then copy_ into this fp32 storage and stay current.
                    bias.data = bias.data.to(torch.float32)
            return
        elif self.is_sail_deepgemm_moe_runner_backend_enabled():
            from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
                preprocess_sail_mxfp4_scales,
            )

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

            w13_scale = preprocess_sail_mxfp4_scales(
                torch.stack(processed_w13_scale, dim=0)
            )
            layer.w13_weight_scale = Parameter(w13_scale, requires_grad=False)
            w2_scale = preprocess_sail_mxfp4_scales(
                torch.stack(processed_w2_scale, dim=0)
            )
            layer.w2_weight_scale = Parameter(w2_scale, requires_grad=False)
            layer._mxfp4_backend = "deep_gemm"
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
        # Expert Parallelism.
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
        # The loader (gpt_oss.py) records how many channels this rank got: the
        # last ranks of a whole-block shard load fewer than N_un (672 of 736 at
        # tp=4 on rank 3, 576 of 768 when the config is wider than the
        # checkpoint). The rest of the buffer keeps the
        # _UE8M0_ONE fill and must stay out of Humming's range as well.
        N_real = min(N_un, getattr(layer, "loaded_intermediate_size", N_un))

        def _stack_up_gate_w13(
            unpadded_w13,
            last_pad,
            last_un,
            preserve_expert_range=False,
            last_real=None,
            rows_real=None,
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
            copy_rows = N_un if rows_real is None else min(rows_real, N_un)
            # First half: up (with row + col padding zeros).
            out[:, :copy_rows, :copy_un] = up_rows[:, :copy_rows, :copy_un]
            # Second half: gate.
            out[:, N_pad : N_pad + copy_rows, :copy_un] = gate_rows[
                :, :copy_rows, :copy_un
            ]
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
            rows_real=N_real if self._use_sm90_humming else None,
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
            unpadded,
            last_pad,
            last_un,
            preserve_expert_range=False,
            k_real=None,
            last_real=None,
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
            last_copy = (
                min(last_real, last_un)
                if (preserve_expert_range and last_real is not None)
                else last_un
            )
            out[:, :k_copy, :last_copy] = unpadded[:, :k_copy, :last_copy]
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
            last_real=-(-N_real // sf_block_size),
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
        """Reorder MXFP4 experts for FlashInfer CUTLASS on SM120.

        Convert checkpoint gate/up rows to contiguous [up; gate] halves
        before padding both GEMMs to the 128-element alignment. Swizzle the
        E8M0 scales; the packed FP4 bytes need no further permutation.
        """
        from flashinfer import block_scale_interleave

        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
            materialize_swiglu_params_for_cutlass,
        )

        sf_block_size = 32
        N_un = layer.w13_weight.shape[1] // 2
        K_un = layer.w13_weight.shape[2] * 2
        N_pad = self._padded_intermediate
        K_pad = self._padded_hidden
        E = layer.num_local_experts
        device = layer.w13_weight.device

        config = self.moe_runner_config
        # Standard MXFP4 checkpoints use halves even when the config keeps
        # the default interleave flag. Match the Marlin loader convention.
        interleaved = config.gemm1_alpha is not None and config.gate_up_interleaved

        def _stack_up_gate_w13(unpadded, last_pad, last_un):
            if interleaved:
                gate_rows, up_rows = unpadded[:, 0::2], unpadded[:, 1::2]
            else:
                gate_rows, up_rows = unpadded.split(N_un, dim=1)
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
        w13_bias_padded = _stack_up_gate_w13(
            layer.w13_weight_bias.data.unsqueeze(-1), 1, 1
        ).squeeze(-1)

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

        alpha, beta, limit = materialize_swiglu_params_for_cutlass(config, E, device)
        layer.swiglu_alpha = (
            Parameter(alpha, requires_grad=False) if alpha is not None else None
        )
        layer.swiglu_beta = (
            Parameter(beta, requires_grad=False) if beta is not None else None
        )
        layer.swiglu_limit = (
            Parameter(limit, requires_grad=False) if limit is not None else None
        )
        self._use_swiglu_step = (
            layer.swiglu_limit is not None
            and bool(config.gemm1_clamp_limit)
            and config.gemm1_alpha is None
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
        if self.use_mega_moe and moe_runner_backend.is_flashinfer_mxfp4():
            # MegaMoE uses this method for weight preparation only and calls
            # DeepGEMM directly instead of dispatching through a MoeRunner.
            return

        if moe_runner_backend.is_auto():
            # Must match apply() priority: aiter first.
            if self.use_aiter_moe:
                moe_runner_backend = MoeRunnerBackend.AITER
            elif self.is_sail_deepgemm_moe_runner_backend_enabled():
                moe_runner_backend = MoeRunnerBackend.DEEP_GEMM
            else:
                moe_runner_backend = MoeRunnerBackend.TRITON

        if _is_sail and moe_runner_backend.is_deep_gemm():
            # The shared expert's side stream still reads the input, so combine must
            # not overwrite that buffer.
            moe_runner_config.inplace = False

        if moe_runner_backend.is_hpc_ops():
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
            return

        if moe_runner_backend.is_aiter():
            # MXFP4 hard-codes Swiglu in the AITER kernel path, so the
            # checkpoint's "silu" has to be translated. K3's SiTU and Ergo's
            # non-gated ReLU² are the activations the kernel selects on its
            # own -- leave them alone. AITER's Swiglu is GPT-OSS's, and the
            # gfx1250 kernel also has SiLU, so only gemm1_alpha asks for it there.
            aiter_config = moe_runner_config
            if aiter_config.activation not in ("situ", "relu2") and not (
                is_gfx1250_supported() and aiter_config.gemm1_alpha is None
            ):
                aiter_config = replace(aiter_config, activation="swiglu")
            self.runner = MoeRunner(moe_runner_backend, aiter_config)
        elif (
            moe_runner_backend.is_triton()
            or moe_runner_backend.is_marlin()
            or moe_runner_backend.is_deep_gemm()
        ):
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
        elif moe_runner_backend.is_flashinfer_batch_invariant():
            from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                DIRECT_WEIGHT_UPDATE_ERROR,
                FlashInferBiLayerState,
            )
            from sglang.srt.layers.moe.utils import is_moe_runner_backend_explicit

            if not self.use_flashinfer_batch_invariant:
                self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)
                return
            bi_mode, reason = self._resolve_flashinfer_bi_mode_and_reason(
                moe_runner_config,
                with_bias=self.with_bias,
                device=layer.w13_weight.device,
            )
            if reason is None:
                self._bi_mode = bi_mode
                self._bi_state = FlashInferBiLayerState(bi_mode)
                if moe_runner_config.is_gated:
                    layer._direct_weight_update_error = DIRECT_WEIGHT_UPDATE_ERROR
                self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
            elif is_moe_runner_backend_explicit(
                MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            ):
                raise ValueError(
                    "--moe-runner-backend flashinfer_batch_invariant cannot serve "
                    f"this MXFP4 MoE layer: {reason}"
                )
            else:
                raise RuntimeError(
                    "Mxfp4MoEMethod allocated unpadded FlashInfer batch-invariant "
                    "weights in create_weights, but create_moe_runner later rejected "
                    f"the layer ({reason}); refusing to run Triton on unpadded weights."
                )
        elif moe_runner_backend.is_flashinfer_prims_ts():
            from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts_plans import (
                validate_prims_ts_capabilities,
            )

            if moe_runner_config.is_gated or moe_runner_config.activation != "relu2":
                raise NotImplementedError(
                    "--moe-runner-backend flashinfer_prims_ts with MXFP4 experts "
                    "supports non-gated ReLU2 experts (Ergo) only."
                )
            validate_prims_ts_capabilities(is_mxfp4=True)
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
        elif moe_runner_backend.is_flashinfer_cutedsl():
            if moe_runner_config.no_combine:
                raise NotImplementedError(
                    "MXFP4 experts on --moe-runner-backend flashinfer_cutedsl "
                    "do not support no_combine=True (uncombined per-expert routes)."
                )
            if moe_runner_config.is_gated:
                raise NotImplementedError(
                    "MXFP4 experts on --moe-runner-backend flashinfer_cutedsl "
                    "support non-gated activations only, got "
                    f"{moe_runner_config.activation!r}."
                )
            if not get_moe_a2a_backend().is_none():
                raise NotImplementedError(
                    "MXFP4 experts on --moe-runner-backend flashinfer_cutedsl "
                    "require --moe-a2a-backend none."
                )
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl  # noqa: F401

            layer._cutedsl_wrapper = None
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
        """MXFP4 x BF16 MoE via Humming SM90 W4A16 (when supported) or the Marlin runner.

        The quant_info (incl. the dispatcher's EP mapping) is shared with
        :class:`~sglang.srt.layers.quantization.mxfp4_marlin_moe.Mxfp4MarlinMoEMethod`;
        only the input padding is local (``hidden_size`` is pre-rounded to the
        Marlin-padded width at create_weights).
        """
        if getattr(layer, "_use_humming_mxfp4", False):
            from sglang.srt.layers.quantization.mxfp4_humming_sm90_moe import (
                apply_humming_mxfp4_moe,
            )

            return apply_humming_mxfp4_moe(
                layer, dispatch_output, self.hidden_size, self.hidden_pad
            )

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
        """SM120 MXFP8 x MXFP4 MoE via FlashInfer CUTLASS."""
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
            use_swiglu_step=self._use_swiglu_step,
            padded_hidden=self._padded_hidden,
        )
        return self.runner.run(dispatch_output, quant_info)

    def _apply_sm100_trtllm_gen(self, layer, dispatch_output):
        quant_info = self.trtllm_gen_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)

    def uses_trtllm_situ_routed(self) -> bool:
        return (
            self.use_flashinfer
            and not self.use_marlin
            and self._fi_kernel == "trtllm_sm100"
            and self.flashinfer_mxfp4_moe_precision == "default"
            and self.moe_runner_config.activation == "situ"
        )

    def runs_trtllm_situ_routed(self) -> bool:
        # MegaMoE keeps DeepGEMM-layout weights and never runs the trtllm-gen op.
        return self.uses_trtllm_situ_routed() and not self.use_mega_moe

    def trtllm_gen_quant_info(
        self, layer: torch.nn.Module
    ) -> FlashInferTrtllmGenMxfp4MoeQuantInfo:
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmGenMxfp4MoeQuantInfo,
        )

        return FlashInferTrtllmGenMxfp4MoeQuantInfo(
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
            use_cuda_mxfp4_decode_moe=layer.use_cuda_mxfp4_decode_moe,
            use_cuda_mxfp4_prefill_moe=layer.use_cuda_mxfp4_prefill_moe,
        )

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

        if self._bi_state is not None:
            return self.runner.run(
                dispatch_output, self._bi_state.build_quant_info(layer)
            )

        if self.use_cutedsl:
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
                CuteDslFp4MoeQuantInfo,
                ensure_cutedsl_wrapper,
            )

            ensure_cutedsl_wrapper(layer, quant_mode="w4a8")
            w1_alpha, _, w2_alpha = layer._cutedsl_scales
            quant_info = CuteDslFp4MoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                w13_weight_sf=layer.w13_weight_scale,
                w2_weight_sf=layer.w2_weight_scale,
                w1_alpha=w1_alpha,
                w2_alpha=w2_alpha,
                a1_scale=None,
                a2_scale=None,
                wrapper=layer._cutedsl_wrapper,
                quant_mode="w4a8",
            )
            return self.runner.run(dispatch_output, quant_info)
        if self.use_prims_ts:
            from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts import (
                FlashInferPrimsTsMoeQuantInfo,
            )

            quant_info = FlashInferPrimsTsMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w13_scale=layer.w13_weight_scale.view(torch.float8_e4m3fn),
                w2_weight=layer.w2_weight,
                w2_scale=layer.w2_weight_scale.view(torch.float8_e4m3fn),
                num_experts=layer.num_experts,
                num_local_experts=layer.num_local_experts,
                intermediate_size=layer.intermediate_size_per_partition,
                output_scales=layer.prims_ts_output_scales,
            )
            return self.runner.run(dispatch_output, quant_info)

        if self.use_hpc_ops:
            from sglang.srt.layers.moe.moe_runner.hpc_ops import HpcOpsMoeQuantInfo

            quant_info = HpcOpsMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                block_quant=True,
                global_num_experts=int(layer.num_experts),
                w13_weight_scale_inv=layer.w13_weight_scale,
                w2_weight_scale_inv=layer.w2_weight_scale,
                sm120_mx=True,
            )
            return self.runner.run(dispatch_output, quant_info)

        if self.use_deep_gemm:
            # Covers every DeepGEMM flavor: NVIDIA's W4A8 and SAIL's W4A16 /
            # FP4xFF4. Handles standard AND deepep_ll/deepep_normal dispatch
            # formats via the runner's registered pre/post-permute functions.
            # Must run before the `.topk_output` unpack below: deepep dispatch
            # outputs carry topk_ids/topk_weights directly and have no
            # `.topk_output`.
            from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

            if self.use_deepgemm_mxfp4_w4a16_valu or self.use_deepgemm_mxfp4_w4a16_mma:
                # BF16 activations against MXFP4 weights.
                quant_info = DeepGemmMoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    use_mxfp4_w4a16=True,
                    w13_scale=layer.w13_weight_scale,
                    w2_scale=layer.w2_weight_scale,
                    block_shape=[0, 32],
                )
            elif _is_sail:
                # FP4xFF4: both operands stay MXFP4 and the GEMM applies the
                # bias, so the scales keep their checkpoint layout.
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
                # NVIDIA W4A8: MXFP4 weights with fp8 per-token-group-128
                # activations, hence the FP4-expert scale recipes.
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
                    layer.cpu_mxfp4_quant_method,
                    layer.w13_weight_scale,  # w1_scale
                    layer.w2_weight_scale,  # w2_scale
                    layer.w13_weight_shift,  # w1_zp / group_shifts
                    layer.w2_weight_shift,  # w2_zp / group_shifts
                    None,  # block_size
                    getattr(layer, "w13_weight_bias", None),
                    getattr(layer, "w2_weight_bias", None),
                    layer.moe_runner_config.gemm1_alpha,
                    (
                        layer.moe_runner_config.gemm1_clamp_limit
                        if layer.moe_runner_config.gemm1_clamp_limit is not None
                        else layer.moe_runner_config.swiglu_limit
                    ),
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
            moe_runner_config = self.moe_runner_config
            topk_weights, topk_ids = route_dropped_experts_to_local(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                moe_runner_config=moe_runner_config,
            )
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
                activation=(
                    "gelu"
                    if moe_runner_config.activation == "gelu_tanh"
                    else moe_runner_config.activation
                ),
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

        quant_info = TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            b13=getattr(layer, "w13_weight_bias", None),
            b2=getattr(layer, "w2_weight_bias", None),
        )
        return self.runner.run(dispatch_output, quant_info)

    @staticmethod
    def _shuffle_aiter_non_gated_weights(layer: torch.nn.Module) -> None:
        """Preshuffle non-gated MXFP4 experts (Ergo's ReLU²) for AITER's A16W4 stages.

        w13 holds the single up projection, so none of the gate/up row permutations of
        the gated path apply: both projections take the ``gate_up=False`` preshuffle.
        """
        num_local_experts = layer.w13_weight.shape[0]
        layer.w13_weight.data = shuffle_weight_a16w4(layer.w13_weight, 16, False)
        layer.w2_weight.data = shuffle_weight_a16w4(layer.w2_weight, 16, False)
        w13_scale = shuffle_scale_a16w4(
            layer.w13_weight_scale.view(-1, layer.w13_weight_scale.shape[-1]),
            num_local_experts,
            False,
        )
        w2_scale = shuffle_scale_a16w4(
            layer.w2_weight_scale.view(-1, layer.w2_weight_scale.shape[-1]),
            num_local_experts,
            False,
        )
        layer.w13_weight.is_shuffled = True
        layer.w2_weight.is_shuffled = True
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale, requires_grad=False)

    @staticmethod
    def _shuffle_aiter_gfx1250_weights(
        layer: torch.nn.Module, gate_up_interleaved: bool
    ) -> None:
        # AITER's gfx1250 fused_moe reads w13 weights, scales and bias with gate and up
        # rows alternating, and block scales in its own n32k4 layout.
        from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

        num_local_experts, n, _ = layer.w13_weight.shape
        w13_order = {}
        if not gate_up_interleaved:
            w13_order = {"is_guinterleave": True, "gate_up": True}
            w13_bias = getattr(layer, "w13_weight_bias", None)
            if w13_bias is not None:
                w13_bias.data = (
                    w13_bias.data.view(-1, 2, n // 2).transpose(1, 2).reshape(-1, n)
                )

        layer.w13_weight.data = moe_shuffle_weight(
            layer.w13_weight.data, num_local_experts, **w13_order
        )
        layer.w2_weight.data = moe_shuffle_weight(
            layer.w2_weight.data, num_local_experts
        )
        layer.w13_weight.is_shuffled = True
        layer.w2_weight.is_shuffled = True
        w13_scale = moe_shuffle_scale(
            layer.w13_weight_scale.data, num_local_experts, **w13_order
        )
        w2_scale = moe_shuffle_scale(layer.w2_weight_scale.data, num_local_experts)
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale, requires_grad=False)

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
        if getattr(layer, "situ_gate_up_interleaved", False) or (
            is_gfx1250_supported() and self.moe_runner_config.is_gated
        ):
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


class Mxfp4OnlineMoEMethod(Mxfp4MoEMethod):
    def create_weights(self, layer, *args, **extra):
        h = args[1] if len(args) > 1 else extra["hidden_size"]
        inter = args[2] if len(args) > 2 else extra["intermediate_size_per_partition"]
        layer._online_mxfp4_dims = (getattr(layer, "hidden_size_unpadded", h), inter)
        super().create_weights(layer, *args, **extra)
        if (base := extra.get("weight_loader")) is not None:
            for pn in ("w13_weight", "w2_weight"):
                getattr(layer, pn).weight_loader = self._wrap_loader(layer, pn, base)

    def _wrap_loader(self, layer, pn: str, base):
        def _shard(w: torch.Tensor, dim: int, split: bool = False) -> torch.Tensor:
            if layer.use_presharded_weights or (tp := layer.moe_tp_size) <= 1:
                return w
            if split:
                return torch.cat([_shard(h, dim) for h in w.chunk(2, dim=dim)], dim=dim)
            if w.shape[dim] % tp:
                raise ValueError(f"Online MXFP4 {pn}: {w.shape[dim]} % {tp} != 0")
            sz = w.shape[dim] // tp
            return w.narrow(dim, sz * layer.moe_tp_rank, sz)

        def _loader(param, loaded_weight, weight_name, shard_id, expert_id=None):
            w, sid = loaded_weight, shard_id
            if w.dtype == torch.uint8:
                a = () if expert_id is None and sid in ("w13", "w2") else (expert_id,)
                return base(param, w, weight_name, sid, *a)
            if not w.is_floating_point():
                msg = f"Online MXFP4 expects float: {weight_name} ({w.dtype})"
                raise ValueError(msg)
            gated = getattr(_moe_runner_config(layer, self), "is_gated", True)
            split = sid == "w13" and gated
            if sid in ("w13", "w2") and w.ndim == 3:
                if w.shape[0] == layer.num_local_experts:
                    w = _shard(w, 1 if sid == "w13" else 2, split)
                    return self.load_online_slab(layer, pn, slice(0, w.shape[0]), w)
                for ge, ew in enumerate(w):
                    if les := list(layer._weight_loader_expert_ids(param, ge)):
                        sw = _shard(ew, 0 if sid == "w13" else 1, split)
                        for le in les:
                            self._quantize_expert_slice(layer, pn, le, sw, sid)
                return
            sw = _shard(w, 0 if sid != "w2" else 1, split)
            for le in layer._weight_loader_expert_ids(param, expert_id):
                self._quantize_expert_slice(layer, pn, le, sw, sid)

        return _loader

    def _quantize_expert_slice(self, layer, pn, eid, weight, sid=None) -> None:
        pk, sc = getattr(layer, pn).data, getattr(layer, f"{pn}_scale").data
        if pk.dtype != torch.uint8 or sc.dtype != torch.uint8:
            raise ValueError(f"Online MXFP4 {pn} needs uint8: {pk.dtype}/{sc.dtype}")
        gated = getattr(_moe_runner_config(layer, self), "is_gated", True)
        h, inter = getattr(layer, "_online_mxfp4_dims", None) or (
            getattr(layer, "hidden_size_unpadded", layer.hidden_size),
            layer.intermediate_size_per_partition,
        )
        r_exp = 2 * inter if gated and sid not in ("w1", "w3") else inter
        exp = (r_exp, h) if pn == "w13_weight" else (h, inter)
        if tuple(weight.shape) != exp or weight.shape[1] % 32 != 0:
            raise ValueError(f"Online MXFP4 {pn}: {tuple(weight.shape)} != {exp}")
        nr, k = weight.shape
        ep, es = quantize_to_mxfp4(weight.to(pk.device))
        for dst, src, cols, fill in (
            (pk, ep, k // 2, 0),
            (sc, es, k // 32, _UE8M0_ONE),
        ):
            if pn == "w13_weight" and gated:
                pr = dst.shape[1] // 2
                if sid in ("w1", "w3"):
                    off = 0 if sid == "w1" else pr
                    dst[eid, off : off + pr].fill_(fill)
                    dst[eid, off : off + nr, :cols] = src
                else:
                    r = nr // 2
                    dst[eid].fill_(fill)
                    dst[eid, :r, :cols], dst[eid, pr : pr + r, :cols] = src[:r], src[r:]
            else:
                if nr != dst.shape[1] or cols != dst.shape[2]:
                    dst[eid].fill_(fill)
                dst[eid, :nr, :cols] = src

    def load_online_slab(self, layer, pn: str, loc_sl: slice, slab: torch.Tensor):
        eids = range(*loc_sl.indices(getattr(layer, pn).shape[0]))
        if not slab.is_floating_point() or len(eids) != slab.shape[0]:
            raise ValueError(
                f"Online MXFP4 {pn}: {slab.dtype} {slab.shape[0]}/{len(eids)}"
            )
        for eid, w in zip(eids, slab):
            self._quantize_expert_slice(layer, pn, eid, w)

    def process_weights_after_loading(self, layer, *, dummy_weights: bool = False):
        # dummy_weights is not forwarded: an online load cuts experts evenly and
        # refuses a partial group, so a dummy load must check that width too.
        rc = _moe_runner_config(layer, self)
        if rc is not None and getattr(rc, "is_gated", True):
            layer.moe_runner_config = self.moe_runner_config = replace(
                rc, gate_up_interleaved=False
            )
        super().process_weights_after_loading(layer)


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
            raise ValueError(
                "Online MXFP4 MoE quantization runs only on the aiter MoE runner; "
                f"--moe-runner-backend {moe_runner_backend.value} with "
                f"--moe-a2a-backend {get_moe_a2a_backend().value} does not select it."
            )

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
