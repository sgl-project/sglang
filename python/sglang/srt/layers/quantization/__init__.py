# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://raw.githubusercontent.com/vllm-project/vllm/v0.5.5/vllm/model_executor/layers/quantization/__init__.py
from __future__ import annotations

from collections.abc import Callable, Iterator, MutableMapping
from importlib import import_module
from typing import Dict, Optional, Type

from sglang.srt.layers.quantization.base_config import QuantizationConfig

_BASE_METHOD_SPECS: Dict[str, str] = {
    "inkling2": "inkling2:Inkling2QuantConfig",
    "fp8": "fp8:Fp8Config",
    "mxfp8": "fp8:Fp8Config",
    "minimax_m3_nvfp4": "minimax_m3_nvfp4:MiniMaxM3Nvfp4Config",
    "blockwise_int8": "blockwise_int8:BlockInt8Config",
    "modelopt": "modelopt_quant:ModelOptFp8Config",
    "modelopt_fp8": "modelopt_quant:ModelOptFp8Config",
    "modelopt_fp4": "modelopt_quant:ModelOptFp4Config",
    "nvfp4_online": "nvfp4_online:NvFp4OnlineConfig",
    "modelopt_mixed": "modelopt_quant:ModelOptMixedPrecisionConfig",
    "w8a8_int8": "w8a8_int8:W8A8Int8Config",
    "w8a8_fp8": "w8a8_fp8:W8A8Fp8Config",
    "awq": "awq:AWQConfig",
    "awq_marlin": "awq:AWQMarlinConfig",
    "bitsandbytes": "bitsandbytes:BitsAndBytesConfig",
    "gguf": "gguf:GGUFConfig",
    "gptq_marlin": "gptq:GPTQMarlinConfig",
    "moe_wna16": "moe_wna16:MoeWNA16Config",
    "compressed-tensors": "compressed_tensors.compressed_tensors:CompressedTensorsConfig",
    "w4afp8": "w4afp8:W4AFp8Config",
    "petit_nvfp4": "petit:PetitNvFp4Config",
    "quark": "quark.quark:QuarkConfig",
    "quark_mxfp4": "quark.quark:QuarkConfig",
    "auto-round": "auto_round:AutoRoundConfig",
    "auto-round-int8": "w8a8_int8:W8A8Int8Config",
    "modelslim": "modelslim.modelslim:ModelSlimConfig",
    "quark_int4fp8_moe": "quark_int4fp8_moe:QuarkInt4Fp8Config",
    "humming": "humming:HummingConfig",
    "mxfp_w4a8": "npu_mxfp4:Mxfp4W4A8Config",
    "mistral5_mx": "mistral5_mx:Mistral5MxConfig",
}
_CPU_METHOD_SPECS: Dict[str, str] = {
    "fp8": "fp8:Fp8Config",
    "w8a8_int8": "w8a8_int8:W8A8Int8Config",
    "compressed-tensors": "compressed_tensors.compressed_tensors:CompressedTensorsConfig",
    "awq": "awq:AWQCPUConfig",
    "gptq": "gptq:CPUGPTQConfig",
    "mxfp4": "mxfp4:Mxfp4Config",
    "auto-round": "auto_round:AutoRoundConfig",
}
_EXTRA_CLASS_SPECS = (
    "gptq:GPTQAscendConfig",
    "gptq:GPTQConfig",
    "gptq:GPTQXPUConfig",
    "awq:AWQXPUConfig",
    "npu_mxfp4_w4a4:Mxfp4W4A4Config",
    "mlx:MlxQuantizationConfig",
)
_CLASS_TO_MODULE: Dict[str, str] = {
    c: m
    for s in (
        *_BASE_METHOD_SPECS.values(),
        *_CPU_METHOD_SPECS.values(),
        *_EXTRA_CLASS_SPECS,
    )
    for m, c in (s.split(":"),)
}


def __getattr__(name: str):
    module_name = _CLASS_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    config = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = config
    return config


class _LazyQuantizationMethods(MutableMapping[str, Type[QuantizationConfig]]):
    """Mapping from quantization method name to QuantizationConfig loaded on demand."""

    def __init__(
        self,
        builder: Callable[[], Dict[str, str]],
        entries: Optional[Dict[str, str | Type[QuantizationConfig]]] = None,
    ) -> None:
        self._builder, self._data = builder, entries

    def _entries(self) -> Dict[str, str | Type[QuantizationConfig]]:
        if self._data is None:
            self._data = self._builder()
        return self._data

    def __getitem__(self, key: str) -> Type[QuantizationConfig]:
        entries = self._entries()
        value = entries[key]
        if isinstance(value, str):
            _, cls_name = value.split(":")
            value = (
                globals()[cls_name] if cls_name in globals() else __getattr__(cls_name)
            )
            entries[key] = value
        return value

    def __setitem__(self, key: str, value: Type[QuantizationConfig]) -> None:
        self._entries()[key] = value

    def __delitem__(self, key: str) -> None:
        del self._entries()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries())

    def __len__(self) -> int:
        return len(self._entries())

    def __contains__(self, key: object) -> bool:
        return key in self._entries()

    def copy(self) -> _LazyQuantizationMethods:
        return _LazyQuantizationMethods(self._builder, dict(self._entries()))

    def clear(self) -> None:
        self._data = {}

    def update(self, other=(), **kwargs) -> None:
        if isinstance(other, _LazyQuantizationMethods):
            self._entries().update(other._entries())
            for k, v in kwargs.items():
                self[k] = v
            return
        super().update(other, **kwargs)


def _build_base_specs() -> Dict[str, str]:
    from sglang.srt.utils import (
        is_cpu,
        is_cuda,
        is_gfx95_supported,
        is_hip,
        is_mps,
        is_npu,
        is_xpu,
    )

    specs = dict(_BASE_METHOD_SPECS)

    # On XPU the OCP-MoE `Mxfp4Config` path is served by the sgl-kernel-xpu grouped
    # GEMM, which consumes the packed e2m1 + ue8m0 g32 checkpoint layout directly.
    # Other backends without that kernel keep the existing "unknown quantization
    # method" error rather than falling through to a bf16 upcast.
    if is_cpu() or is_cuda() or is_gfx95_supported() or is_xpu():
        specs["mxfp4"] = "mxfp4:Mxfp4Config"
    if is_npu():
        specs.update(
            {
                "gptq": "gptq:GPTQAscendConfig",
                # On NPU, `mxfp4` means single-level W4A4 MXFP4 for dense LLM (the
                # upstream `Mxfp4Config` OCP-MoE path is only registered on
                # cpu/cuda/hip/xpu above, so there is no collision here).
                "mxfp4": "npu_mxfp4_w4a4:Mxfp4W4A4Config",
            }
        )
    if is_cpu():
        # Plain GPTQ is CUDA-only in name: the kernel is gone, but the Intel AMX
        # path below is untouched. `get_quantization_config` rejects anything
        # missing from this registry before it can consult CPU_QUANTIZATION_METHODS,
        # so the key has to exist here for the CPU path to stay reachable.
        specs["gptq"] = "gptq:CPUGPTQConfig"
    if is_hip():
        specs["gptq"] = "gptq:GPTQConfig"
    if is_xpu():
        specs.update(
            {
                "gptq": "gptq:GPTQXPUConfig",
                "awq": "awq:AWQXPUConfig",
            }
        )
    if is_mps():
        specs.update(
            {
                "mlx_q4": "mlx:MlxQuantizationConfig",
                "mlx_q8": "mlx:MlxQuantizationConfig",
            }
        )
    return specs


BASE_QUANTIZATION_METHODS: MutableMapping[str, Type[QuantizationConfig]] = (
    _LazyQuantizationMethods(_build_base_specs)
)
CPU_QUANTIZATION_METHODS: MutableMapping[str, Type[QuantizationConfig]] = (
    _LazyQuantizationMethods(lambda: dict(_CPU_METHOD_SPECS))
)
QUANTIZATION_METHODS: MutableMapping[str, Type[QuantizationConfig]] = (
    _LazyQuantizationMethods(_build_base_specs)
)


def get_quantization_config(quantization: str) -> Type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(
            f"Invalid quantization method: {quantization}. "
            f"Available methods: {list(QUANTIZATION_METHODS.keys())}"
        )
    from sglang.srt.platforms import current_platform
    from sglang.srt.utils import cpu_has_amx_support, is_cpu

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
