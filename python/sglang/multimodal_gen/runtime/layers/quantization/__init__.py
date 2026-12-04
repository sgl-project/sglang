# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from typing import Literal, get_args

from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)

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
    "mxfp4_npu",
    "convrot_int8",
    "nvfp4",
    "w8a8_int",
]

QUANTIZATION_METHODS: list[str] = list(get_args(QuantizationMethods))

# Methods whose no-argument config loads BF16/FP16 weights and quantizes them
# after loading; these are the ones that take --quantization-ignored-layers.
ONLINE_QUANTIZATIONS = frozenset({"fp8", "mxfp4", "convrot_int8", "nvfp4", "w8a8_int"})


def get_quantization_config(quantization: str) -> type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(f"Invalid quantization method: {quantization}")

    # Quantized linear methods import LinearBase; load them after module initialization.
    from sglang.multimodal_gen.runtime.layers.quantization.auto_round import (
        AutoRoundConfig,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
        BitsAndBytesConfig,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config import (
        ConvRotInt8Config,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
    from sglang.multimodal_gen.runtime.layers.quantization.modelopt_fp8 import (
        ModelOptFp8Config as ModelOptFp8DiffusionConfig,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptFp8Config,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.modelslim import (
        ModelSlimConfig,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from sglang.multimodal_gen.runtime.layers.quantization.mxfp4_npu import (
        NPUMXFP4Config,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import MXFP8Config
    from sglang.multimodal_gen.runtime.layers.quantization.nvfp4_online import (
        NVFP4OnlineConfig,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.w8a8_int_npu import (
        NPUOnlineW8A8DiffusionConfig,
    )

    method_to_config: dict[str, type[QuantizationConfig]] = {
        "auto-round": AutoRoundConfig,
        "modelopt": ModelOptFp8DiffusionConfig,
        "modelopt_fp8": ModelOptFp8Config,
        "modelopt_fp4": ModelOptFp4Config,
        "bitsandbytes": BitsAndBytesConfig,
        "modelslim": ModelSlimConfig,
        "fp8": Fp8Config,
        "mxfp4": Mxfp4Config,
        "mxfp8": MXFP8Config,
        "mxfp4_npu": NPUMXFP4Config,
        "convrot_int8": ConvRotInt8Config,
        "nvfp4": NVFP4OnlineConfig,
        "w8a8_int": NPUOnlineW8A8DiffusionConfig,
    }

    return method_to_config[quantization]


__all__ = [
    "ONLINE_QUANTIZATIONS",
    "QuantizationMethods",
    "QuantizationConfig",
    "get_quantization_config",
    "QUANTIZATION_METHODS",
]
