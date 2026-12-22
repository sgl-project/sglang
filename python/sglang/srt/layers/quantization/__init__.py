# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://raw.githubusercontent.com/vllm-project/vllm/v0.5.5/vllm/model_executor/layers/quantization/__init__.py
from __future__ import annotations

from collections.abc import MutableMapping
import importlib
from typing import Dict, Tuple, Type

from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.platforms import current_platform
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_hip,
    is_mps,
    is_npu,
    is_xpu,
)

_is_gfx95_supported = is_gfx95_supported()

_BASE_QUANTIZATION_SPECS: Dict[str, Tuple[str, str]] = {
    "inkling2": ("sglang.srt.layers.quantization.inkling2", "Inkling2QuantConfig"),
    "fp8": ("sglang.srt.layers.quantization.fp8", "Fp8Config"),
    "mxfp8": ("sglang.srt.layers.quantization.fp8", "Fp8Config"),
    "minimax_m3_nvfp4": (
        "sglang.srt.layers.quantization.minimax_m3_nvfp4",
        "MiniMaxM3Nvfp4Config",
    ),
    "blockwise_int8": (
        "sglang.srt.layers.quantization.blockwise_int8",
        "BlockInt8Config",
    ),
    "modelopt": (
        "sglang.srt.layers.quantization.modelopt_quant",
        "ModelOptFp8Config",
    ),  # Auto-detect, defaults to FP8
    "modelopt_fp8": (
        "sglang.srt.layers.quantization.modelopt_quant",
        "ModelOptFp8Config",
    ),
    "modelopt_fp4": (
        "sglang.srt.layers.quantization.modelopt_quant",
        "ModelOptFp4Config",
    ),
    "nvfp4_online": (
        "sglang.srt.layers.quantization.nvfp4_online",
        "NvFp4OnlineConfig",
    ),
    "modelopt_mixed": (
        "sglang.srt.layers.quantization.modelopt_quant",
        "ModelOptMixedPrecisionConfig",
    ),
    "w8a8_int8": ("sglang.srt.layers.quantization.w8a8_int8", "W8A8Int8Config"),
    "w8a8_fp8": ("sglang.srt.layers.quantization.w8a8_fp8", "W8A8Fp8Config"),
    "awq": ("sglang.srt.layers.quantization.awq", "AWQConfig"),
    "awq_marlin": ("sglang.srt.layers.quantization.awq", "AWQMarlinConfig"),
    "bitsandbytes": (
        "sglang.srt.layers.quantization.bitsandbytes",
        "BitsAndBytesConfig",
    ),
    "gguf": ("sglang.srt.layers.quantization.gguf", "GGUFConfig"),
    "gptq_marlin": ("sglang.srt.layers.quantization.gptq", "GPTQMarlinConfig"),
    "moe_wna16": ("sglang.srt.layers.quantization.moe_wna16", "MoeWNA16Config"),
    "compressed-tensors": (
        "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors",
        "CompressedTensorsConfig",
    ),
    "w4afp8": ("sglang.srt.layers.quantization.w4afp8", "W4AFp8Config"),
    "petit_nvfp4": ("sglang.srt.layers.quantization.petit", "PetitNvFp4Config"),
    "quark": ("sglang.srt.layers.quantization.quark.quark", "QuarkConfig"),
    "quark_mxfp4": ("sglang.srt.layers.quantization.quark.quark", "QuarkConfig"),
    "auto-round": ("sglang.srt.layers.quantization.auto_round", "AutoRoundConfig"),
    "auto-round-int8": ("sglang.srt.layers.quantization.w8a8_int8", "W8A8Int8Config"),
    "modelslim": (
        "sglang.srt.layers.quantization.modelslim.modelslim",
        "ModelSlimConfig",
    ),
    "quark_int4fp8_moe": (
        "sglang.srt.layers.quantization.quark_int4fp8_moe",
        "QuarkInt4Fp8Config",
    ),
    "humming": ("sglang.srt.layers.quantization.humming", "HummingConfig"),
    "mxfp_w4a8": ("sglang.srt.layers.quantization.npu_mxfp4", "Mxfp4W4A8Config"),
    "mistral5_mx": ("sglang.srt.layers.quantization.mistral5_mx", "Mistral5MxConfig"),
}

# On XPU the OCP-MoE `Mxfp4Config` path is served by the sgl-kernel-xpu grouped
# GEMM, which consumes the packed e2m1 + ue8m0 g32 checkpoint layout directly.
# Other backends without that kernel keep the existing "unknown quantization
# method" error rather than falling through to a bf16 upcast.
if is_cpu() or is_cuda() or _is_gfx95_supported or is_xpu():
    _BASE_QUANTIZATION_SPECS["mxfp4"] = (
        "sglang.srt.layers.quantization.mxfp4",
        "Mxfp4Config",
    )

if is_npu():
    _BASE_QUANTIZATION_SPECS.update(
        {
            "gptq": ("sglang.srt.layers.quantization.gptq", "GPTQAscendConfig"),
            # On NPU, `mxfp4` means single-level W4A4 MXFP4 for dense LLM (the
            # upstream `Mxfp4Config` OCP-MoE path is only registered on
            # cpu/cuda/hip/xpu above, so there is no collision here).
            "mxfp4": (
                "sglang.srt.layers.quantization.npu_mxfp4_w4a4",
                "Mxfp4W4A4Config",
            ),
        }
    )

if is_cpu():
    # Plain GPTQ is CUDA-only in name: the kernel is gone, but the Intel AMX
    # path below is untouched. `get_quantization_config` rejects anything
    # missing from this registry before it can consult CPU_QUANTIZATION_METHODS,
    # so the key has to exist here for the CPU path to stay reachable.
    _BASE_QUANTIZATION_SPECS["gptq"] = (
        "sglang.srt.layers.quantization.gptq",
        "CPUGPTQConfig",
    )

if is_hip():
    _BASE_QUANTIZATION_SPECS["gptq"] = (
        "sglang.srt.layers.quantization.gptq",
        "GPTQConfig",
    )

if is_xpu():
    _BASE_QUANTIZATION_SPECS.update(
        {
            "gptq": ("sglang.srt.layers.quantization.gptq", "GPTQXPUConfig"),
            "awq": ("sglang.srt.layers.quantization.awq", "AWQXPUConfig"),
        }
    )

if is_mps():
    _BASE_QUANTIZATION_SPECS.update(
        {
            "mlx_q4": ("sglang.srt.layers.quantization.mlx", "MlxQuantizationConfig"),
            "mlx_q8": ("sglang.srt.layers.quantization.mlx", "MlxQuantizationConfig"),
        }
    )

_CPU_QUANTIZATION_SPECS: Dict[str, Tuple[str, str]] = {
    "fp8": ("sglang.srt.layers.quantization.fp8", "Fp8Config"),
    "w8a8_int8": ("sglang.srt.layers.quantization.w8a8_int8", "W8A8Int8Config"),
    "compressed-tensors": (
        "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors",
        "CompressedTensorsConfig",
    ),
    "awq": ("sglang.srt.layers.quantization.awq", "AWQCPUConfig"),
    "gptq": ("sglang.srt.layers.quantization.gptq", "CPUGPTQConfig"),
    "mxfp4": ("sglang.srt.layers.quantization.mxfp4", "Mxfp4Config"),
    "auto-round": ("sglang.srt.layers.quantization.auto_round", "AutoRoundConfig"),
}


class _LazyQuantizationRegistry(MutableMapping):
    def __init__(self, specs: Dict[str, Tuple[str, str]]):
        self._specs = dict(specs)
        self._loaded: Dict[str, Type[QuantizationConfig]] = {}

    def __getitem__(self, key: str) -> Type[QuantizationConfig]:
        if key not in self._loaded:
            mod_name, attr = self._specs[key]
            self._loaded[key] = getattr(importlib.import_module(mod_name), attr)
        return self._loaded[key]

    def __setitem__(self, key: str, value: Type[QuantizationConfig]) -> None:
        self._loaded[key] = value
        self._specs.setdefault(key, ("", ""))

    def __delitem__(self, key: str) -> None:
        if key not in self._specs and key not in self._loaded:
            raise KeyError(key)
        self._specs.pop(key, None)
        self._loaded.pop(key, None)

    def __iter__(self):
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, key: object) -> bool:
        return key in self._specs


BASE_QUANTIZATION_METHODS = _LazyQuantizationRegistry(_BASE_QUANTIZATION_SPECS)
CPU_QUANTIZATION_METHODS = _LazyQuantizationRegistry(_CPU_QUANTIZATION_SPECS)
QUANTIZATION_METHODS = _LazyQuantizationRegistry(_BASE_QUANTIZATION_SPECS)


def get_quantization_config(quantization: str) -> Type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(
            f"Invalid quantization method: {quantization}. "
            f"Available methods: {list(QUANTIZATION_METHODS.keys())}"
        )
    from sglang.srt.utils import is_cpu

    if is_cpu() and cpu_has_amx_support():
        if quantization not in CPU_QUANTIZATION_METHODS:
            raise ValueError(
                f"Invalid quantization method on CPU: {quantization}. "
                f"Available methods on CPU: {list(CPU_QUANTIZATION_METHODS.keys())}"
            )
        else:
            return CPU_QUANTIZATION_METHODS[quantization]

    if current_platform.is_out_of_tree():
        config = current_platform.get_quantization_config(quantization)

        # If the platform has a quantization config, use it else use the default
        if config is not None:
            return config

    return QUANTIZATION_METHODS[quantization]
