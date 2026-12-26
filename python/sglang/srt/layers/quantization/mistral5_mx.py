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
"""Mistral 5 checkpoint quantization: MXFP4 routed experts and MXFP8 trunk.

Routed experts are packed MXFP4 (UE8M0 block-32 scales) served by CuTe-DSL MoE
in W4A8 mode or Marlin W4A16 on SM12x. Trunk modules in ``mxfp8_modules``
quantize BF16 + block-32 pow2 scales to MXFP8 at load. Other linears stay BF16.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
from torch.nn import Module, Parameter

from sglang.srt.layers.moe.host_backed_experts import (
    UnshardedExpertLoader,
    allocate_host_backed_weight,
)
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_platform

_MX_BLOCK = 32
_UE8M0_ONE = 127
_FUSED_QKV = ("q_proj", "k_proj", "v_proj")


class Mistral5MxConfig(QuantizationConfig):
    def __init__(self, mxfp8_modules: List[str]) -> None:
        super().__init__()
        self.mxfp8_modules = frozenset(mxfp8_modules)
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
        return 100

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

    @staticmethod
    def use_marlin() -> bool:
        return get_moe_runner_backend().is_marlin() and get_platform().is_sm120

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
            if not (
                get_moe_runner_backend().is_flashinfer_cutedsl() or self.use_marlin()
            ):
                raise NotImplementedError(
                    "Mistral 5 MXFP4 experts require flashinfer_cutedsl or marlin on SM12x."
                )
            return Mistral5Mxfp4MoEMethod(prefix)
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


class Mistral5Mxfp4MoEMethod(Mxfp4MoEMethod):
    """Allocate only the bias-free tensors present in Mistral 5 checkpoints."""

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
        # Marlin pads the intermediate width during repacking. The latent
        # input keeps its checkpoint width, without synthetic expert biases.
        self.hidden_size = hidden_size
        self.hidden_pad = 0
        extra_weight_attrs.pop("with_bias", None)
        shapes = {
            "w13": (num_experts, intermediate_size_per_partition, hidden_size),
            "w2": (num_experts, hidden_size, intermediate_size_per_partition),
        }
        for name, (experts, rows, cols) in shapes.items():
            shape = (experts, rows, cols // 2)
            key = f"{name}_weight"
            weight = Parameter(
                allocate_host_backed_weight(layer, key, shape, dtype=torch.uint8)
                if layer._has_host_backed_weights
                else torch.zeros(shape, dtype=torch.uint8),
                requires_grad=False,
            )
            layer.register_parameter(key, weight)
            scale = Parameter(
                torch.full(
                    (experts, rows, cols // _MX_BLOCK), _UE8M0_ONE, dtype=torch.uint8
                ),
                requires_grad=False,
            )
            layer.register_parameter(f"{key}_scale", scale)
            weight_attrs = scale_attrs = extra_weight_attrs
            if layer._has_host_backed_weights:
                weight_attrs = dict(
                    extra_weight_attrs,
                    weight_loader=UnshardedExpertLoader(
                        layer._host_backed_weights[key]
                    ),
                )
                scale_attrs = dict(
                    extra_weight_attrs,
                    weight_loader=UnshardedExpertLoader(scale.detach()),
                )
            set_weight_attrs(weight, weight_attrs)
            set_weight_attrs(scale, scale_attrs)
            scale.quant_method = "group"

    def process_weights_after_loading(self, layer):
        if layer._has_host_backed_weights:
            for name in layer._host_backed_weights:
                for key in (name, f"{name}_scale"):
                    layer.get_parameter(key).weight_loader.check_complete(key)
        super().process_weights_after_loading(layer)
        for name, host in layer._host_backed_weights.items():
            if layer.get_parameter(name).data_ptr() != host.data_ptr():
                raise RuntimeError(
                    f"{name} lost its host mapping during postprocessing"
                )
