# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from importlib import import_module
from typing import Literal, get_args

from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)

# Importing linear loads this package before LinearBase has been defined.
# Resolve implementations only when requested, after that import can finish.
_CONFIG_IMPORTS = {
    "A6W4Config": ("a6w4", "A6W4Config"),
    "Mxfp6Config": ("mxfp6", "Mxfp6Config"),
    "AutoRoundConfig": ("auto_round", "AutoRoundConfig"),
    "BitsAndBytesConfig": ("bitsandbytes", "BitsAndBytesConfig"),
    "ConvRotInt8Config": ("configs.convrot_int8_config", "ConvRotInt8Config"),
    "Fp8Config": ("fp8", "Fp8Config"),
    "ModelOptFp8DiffusionConfig": ("modelopt_fp8", "ModelOptFp8Config"),
    "ModelOptFp4Config": ("modelopt_quant", "ModelOptFp4Config"),
    "ModelOptFp8Config": ("modelopt_quant", "ModelOptFp8Config"),
    "ModelSlimConfig": ("modelslim", "ModelSlimConfig"),
    "Mxfp4Config": ("mxfp4", "Mxfp4Config"),
    "NPUOnlineW8A8DiffusionConfig": ("w8a8_int_npu", "NPUOnlineW8A8DiffusionConfig"),
    "NVFP4OnlineConfig": ("nvfp4_online", "NVFP4OnlineConfig"),
    "NPUMXFP4Config": ("mxfp4_npu", "NPUMXFP4Config"),
    "MXFP8Config": ("mxfp8", "MXFP8Config"),
}


def __getattr__(name: str):
    # Preserve direct imports of configuration classes from this package.
    if name not in _CONFIG_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, class_name = _CONFIG_IMPORTS[name]
    config = getattr(import_module(f"{__name__}.{module_name}"), class_name)
    globals()[name] = config
    return config


QuantizationMethods = Literal[
    "auto-round",
    "fp8",
    "modelopt",
    "modelopt_fp8",
    "modelopt_fp4",
    "bitsandbytes",
    "modelslim",
    "mxfp8",
    "mxfp4",
    "mxfp6",
    "a6w4",
    "mxfp4_npu",
    "convrot_int8",
    "w8a8_int",
    "nvfp4",
]

QUANTIZATION_METHODS: list[str] = list(get_args(QuantizationMethods))

# Methods whose no-argument config loads BF16/FP16 weights and quantizes them
# after loading; these are the ones that take --quantization-ignored-layers.
ONLINE_QUANTIZATIONS = frozenset(
    {"fp8", "mxfp4", "mxfp6", "mxfp8", "a6w4", "convrot_int8", "nvfp4", "w8a8_int"}
)

# Formats supported for per-layer overrides.
MIXED_PRECISION_FORMATS = frozenset({"fp8", "mxfp4", "convrot_int8"})

_BUILTIN_CONFIG_NAMES = {
    "a6w4": "A6W4Config",
    "mxfp6": "Mxfp6Config",
    "auto-round": "AutoRoundConfig",
    "bitsandbytes": "BitsAndBytesConfig",
    "modelopt": "ModelOptFp8DiffusionConfig",
    "modelopt_fp8": "ModelOptFp8Config",
    "modelopt_fp4": "ModelOptFp4Config",
    "modelslim": "ModelSlimConfig",
    "fp8": "Fp8Config",
    "mxfp4": "Mxfp4Config",
    "mxfp8": "MXFP8Config",
    "mxfp4_npu": "NPUMXFP4Config",
    "convrot_int8": "ConvRotInt8Config",
    "w8a8_int": "NPUOnlineW8A8DiffusionConfig",
    "nvfp4": "NVFP4OnlineConfig",
}


def get_quantization_config(quantization: str) -> type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(f"Invalid quantization method: {quantization}")

    name = _BUILTIN_CONFIG_NAMES[quantization]
    if name in globals():
        return globals()[name]
    return __getattr__(name)


__all__ = [
    "MIXED_PRECISION_FORMATS",
    "ONLINE_QUANTIZATIONS",
    "QUANTIZATION_METHODS",
    "QuantizationConfig",
    "QuantizationMethods",
    "get_quantization_config",
]
