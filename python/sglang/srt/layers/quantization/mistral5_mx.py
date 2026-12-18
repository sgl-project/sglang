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
"""Mistral 5 checkpoint quantization.

The routed experts use packed MXFP4 weights and MXFP8 activations.
Blackwell uses FlashInfer CuTe-DSL and gfx950 uses Triton.
Trunk modules listed in ``mxfp8_modules`` use MXFP8 on Blackwell.
The gfx950 path supports the Flash checkpoint with a BF16 trunk.
"""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch
from torch.nn import Module, Parameter

from sglang.kernels.arch import current_arch
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import is_hip

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_MX_BLOCK = 32
_UE8M0_ONE = 127
_FUSED_QKV = ("q_proj", "k_proj", "v_proj")


class Mistral5MxConfig(QuantizationConfig):
    def __init__(self, mxfp8_modules: List[str]) -> None:
        super().__init__()
        self.mxfp8_modules = frozenset(mxfp8_modules)
        if self.mxfp8_modules and is_hip():
            raise NotImplementedError(
                "Mistral 5 MXFP4 W4A8 on gfx950 requires a BF16 trunk "
                "(no qscale_weight tensors)."
            )
        self.mxfp8_config = Fp8Config(
            is_checkpoint_fp8_serialized=True, use_mxfp8=True, scale_fmt="ue8m0"
        )

    @classmethod
    def get_name(cls) -> str:
        return "mistral5_mx"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 95 if is_hip() else 100

    @staticmethod
    def get_config_filenames() -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> Mistral5MxConfig:
        return cls(mxfp8_modules=config.get("mxfp8_modules", []))

    def is_mxfp8_module(self, prefix: str) -> bool:
        if prefix in self.mxfp8_modules:
            return True
        # q/k/v are listed one by one and quantized together.
        parent, _, leaf = prefix.rpartition(".")
        return leaf == "qkv_proj" and any(
            f"{parent}.{name}" in self.mxfp8_modules for name in _FUSED_QKV
        )

    def get_quant_method(
        self, layer: Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, LinearBase):
            if self.is_mxfp8_module(prefix):
                return Fp8LinearMethod(self.mxfp8_config)
            return UnquantizedLinearMethod()
        if isinstance(layer, FusedMoE):
            if is_hip():
                return Mxfp4W4A8Gfx950MoEMethod()
            return Mxfp4W4A8CuteDslMoEMethod()
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


def _mma_layout_scale(scale: torch.Tensor, *, cols: int) -> Parameter:
    """[E, rows, cols / 32] row-major UE8M0 scales swizzled into the CuTe-DSL
    kernel's MMA layout."""
    from flashinfer.cute_dsl.utils import convert_row_major_sf_to_mma_layout

    num_experts, rows, _ = scale.shape
    mma = convert_row_major_sf_to_mma_layout(
        scale.data.view(torch.uint8),
        m=rows,
        k=cols,
        num_groups=num_experts,
        sf_vec_size=_MX_BLOCK,
    )
    # The kernel checks the MMA view's exact strides: keep the view.
    return Parameter(mma, requires_grad=False)


class _PackedMxfp4MoEMethod(FusedMoEMethodBase):
    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if hidden_size % _MX_BLOCK or intermediate_size_per_partition % _MX_BLOCK:
            raise ValueError(
                f"MXFP4 experts need hidden ({hidden_size}) and per-rank "
                f"intermediate ({intermediate_size_per_partition}) sizes that are "
                f"multiples of {_MX_BLOCK}."
            )
        extra_weight_attrs.pop("with_bias", None)
        shapes = {
            "w13": (num_experts, intermediate_size_per_partition, hidden_size),
            "w2": (num_experts, hidden_size, intermediate_size_per_partition),
        }
        for name, (experts, rows, cols) in shapes.items():
            weight = Parameter(
                torch.zeros(experts, rows, cols // 2, dtype=torch.uint8),
                requires_grad=False,
            )
            layer.register_parameter(f"{name}_weight", weight)
            set_weight_attrs(weight, extra_weight_attrs)
            scale = Parameter(
                torch.full(
                    (experts, rows, cols // _MX_BLOCK), _UE8M0_ONE, dtype=torch.uint8
                ),
                requires_grad=False,
            )
            layer.register_parameter(f"{name}_weight_scale", scale)
            set_weight_attrs(scale, extra_weight_attrs)
            scale.quant_method = "group"


class Mxfp4W4A8CuteDslMoEMethod(_PackedMxfp4MoEMethod):
    """Packed, non-gated MXFP4 experts on FlashInfer CuTe-DSL."""

    def process_weights_after_loading(self, layer: Module) -> None:
        layer.w13_weight_scale = _mma_layout_scale(
            layer.w13_weight_scale, cols=layer.w13_weight.shape[2] * 2
        )
        layer.w2_weight_scale = _mma_layout_scale(
            layer.w2_weight_scale, cols=layer.w2_weight.shape[2] * 2
        )

    def create_moe_runner(
        self, layer: Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        if not get_moe_runner_backend().is_flashinfer_cutedsl():
            raise NotImplementedError(
                "MXFP4 W4A8 experts need --moe-runner-backend flashinfer_cutedsl "
                "(and --speculative-moe-runner-backend flashinfer_cutedsl for MTP)."
            )
        if moe_runner_config.is_gated:
            raise NotImplementedError(
                "MXFP4 W4A8 experts support non-gated activations only, got "
                f"{moe_runner_config.activation!r}."
            )
        if not get_moe_a2a_backend().is_none():
            raise NotImplementedError("MXFP4 W4A8 experts need --moe-a2a-backend none.")
        # Registers the ("none", "flashinfer_cutedsl") fused function.
        import sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl  # noqa: F401

        self.moe_runner_config = moe_runner_config
        layer._cutedsl_wrapper = None
        self.runner = MoeRunner(MoeRunnerBackend.FLASHINFER_CUTEDSL, moe_runner_config)

    def apply(
        self, layer: Module, dispatch_output: StandardDispatchOutput
    ) -> CombineInput:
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


def _load_gfx950_weight(
    loader, tp_size, param, loaded_weight, weight_name, shard_id, expert_id
):
    if "weight_scale" in weight_name and loaded_weight.dtype == torch.float8_e8m0fnu:
        loaded_weight = loaded_weight.view(torch.uint8)
    if loaded_weight.dtype != torch.uint8:
        raise ValueError(f"{weight_name} must contain packed MXFP4 or UE8M0 bytes.")
    rows, cols = param.shape[-2:]
    if shard_id == "w1":
        rows *= tp_size
    elif shard_id == "w2":
        cols *= tp_size
    else:
        raise ValueError(f"Unexpected MXFP4 expert shard: {shard_id!r}.")
    expected_shape = (
        (rows, cols) if expert_id is not None else (param.shape[0], rows, cols)
    )
    if loaded_weight.shape != expected_shape:
        raise ValueError(
            f"{weight_name}: expected {expected_shape}, got {tuple(loaded_weight.shape)}."
        )
    # FusedMoE shards w1 on the row axis and w2 on the packed K axis.
    return loader(param, loaded_weight, weight_name, shard_id, expert_id)


class Mxfp4W4A8Gfx950MoEMethod(_PackedMxfp4MoEMethod):
    """Packed MXFP4 experts on gfx950. Keep row-major scales after load."""

    # Standard TopK folds the scale into the router weights before GEMM2.
    fuse_routed_scaling_factor_in_topk = True

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if params_dtype != torch.bfloat16 or extra_weight_attrs.get("with_bias"):
            raise NotImplementedError("gfx950 MXFP4 experts require BF16 and no bias.")
        tp_size = 1 if layer.use_presharded_weights else layer.moe_tp_size
        extra_weight_attrs["weight_loader"] = partial(
            _load_gfx950_weight, extra_weight_attrs["weight_loader"], tp_size
        )
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )

    def create_moe_runner(
        self, layer: Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        hip = current_arch().hip
        if hip is None or hip.gcn_arch != "gfx950":
            raise NotImplementedError("The ROCm MXFP4 W4A8 experts require gfx950.")
        if not get_moe_runner_backend().is_triton():
            raise NotImplementedError(
                "gfx950 MXFP4 W4A8 experts require --moe-runner-backend triton."
            )
        if layer.moe_ep_size != 1 or not get_moe_a2a_backend().is_none():
            raise NotImplementedError(
                "gfx950 MXFP4 W4A8 experts require --ep-size 1 --moe-a2a-backend none."
            )
        clamp = moe_runner_config.gemm1_clamp_limit
        if (
            moe_runner_config.is_gated
            or moe_runner_config.activation != "relu2"
            or clamp is None
            or not math.isfinite(clamp)
            or clamp <= 0
            or moe_runner_config.apply_router_weight_on_input
            or moe_runner_config.no_combine
            or moe_runner_config.no_combine_rows
            or moe_runner_config.num_fused_shared_experts
        ):
            raise NotImplementedError(
                "gfx950 MXFP4 W4A8 experts require non-gated clamped ReLU2 "
                "and output-weighted routes with a top-k sum."
            )
        # A direct method uses standard TopK and does not create a MoeRunner.
        self.clamp = clamp

    def apply(
        self, layer: Module, dispatch_output: StandardDispatchOutput
    ) -> CombineInput:
        from sglang.kernels.ops.moe.mistral5_mxfp4_gfx950 import fused_mxfp4_experts
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        x = dispatch_output.hidden_states
        topk = dispatch_output.topk_output
        if x.dtype != torch.bfloat16 or not isinstance(topk, StandardTopKOutput):
            raise ValueError(
                "gfx950 MXFP4 experts require BF16 input and standard TopK."
            )
        return StandardCombineInput(
            fused_mxfp4_experts(
                x,
                layer.w13_weight,
                layer.w13_weight_scale,
                layer.w2_weight,
                layer.w2_weight_scale,
                topk.topk_ids,
                topk.topk_weights,
                self.clamp,
            )
        )
