"""Choose SAIL expert methods after the checkpoint scheme has been resolved."""

import logging

from sglang.srt.layers.moe.utils import get_moe_a2a_backend

logger = logging.getLogger(__name__)


def make_mxfp4_moe_method(prefix: str):
    """Native and compressed-tensors MXFP4 share the same expert layout."""
    if get_moe_a2a_backend().is_megamoe():
        from sglang.srt.hardware_backend.sail.quantization.mxfp4_mega_moe import (
            SailMxfp4MegaMoEMethod,
        )

        return SailMxfp4MegaMoEMethod(prefix)
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

    return Mxfp4MoEMethod(prefix=prefix)


def make_compressed_fp8_moe_scheme(weight_quant, input_quant):
    if get_moe_a2a_backend().is_megamoe():
        from sglang.srt.hardware_backend.sail.quantization.fp8_mega_moe_scheme import (
            SailFp8MegaMoEScheme,
        )

        logger.info_once("Using SailFp8MegaMoEScheme")
        return SailFp8MegaMoEScheme(weight_quant, input_quant)
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Fp8MoE,
    )

    # Paged experts match this scheme by exact type.
    logger.info_once("Using CompressedTensorsW8A8Fp8MoE")
    return CompressedTensorsW8A8Fp8MoE(weight_quant, input_quant)


def make_int8_moe_method(config):
    from sglang.srt.hardware_backend.sail.moe.mega_moe_sm80 import selected

    if selected():
        from sglang.srt.hardware_backend.sail.quantization.int8_mega_moe import (
            SailInt8MegaMoEMethod,
        )

        return SailInt8MegaMoEMethod(config)
    from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8MoEMethod

    return W8A8Int8MoEMethod(config)
