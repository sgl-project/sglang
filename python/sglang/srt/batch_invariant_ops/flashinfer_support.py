"""Devices that FlashInfer's batch-invariant kernels support.

FlashInfer states the compute capabilities of each batch-invariant kernel next to
its API. SGLang reads those lists instead of copying them, so a GPU that FlashInfer
adds or drops reaches SGLang with the FlashInfer bump.
"""

from __future__ import annotations

import functools

import torch

from sglang.srt.utils.device import is_flashinfer_available


@functools.lru_cache(maxsize=1)
def has_flashinfer_bi_moe_bf16() -> bool:
    """Whether the installed FlashInfer exposes the batch-invariant BF16
    ``MoELayer`` class and the weight/spec helpers its SGLang runner uses."""
    if not is_flashinfer_available():
        return False
    try:
        from flashinfer.fused_moe import (  # noqa: F401
            BatchInvariantBf16Config,
            MoELayer,
            SwiGLUStep,
        )
        from flashinfer.fused_moe.batch_invariant.api import (  # noqa: F401
            MAX_E,
            MoEWeights,
        )
        from flashinfer.fused_moe.batch_invariant.runner import (  # noqa: F401
            BatchInvariantMoeRunner,
        )
        from flashinfer.fused_moe.batch_invariant.spec import (  # noqa: F401
            MAX_TOP_K,
            activation_of,
        )
    except ImportError:
        return False
    return True


@functools.lru_cache(maxsize=None)
def flashinfer_bi_moe_bf16_sm_supported(device_sm: int) -> bool:
    """Whether SM capability ``device_sm`` (e.g. 100, 103, 107) is supported by
    FlashInfer's ``BatchInvariantBf16Config``."""
    if not has_flashinfer_bi_moe_bf16():
        return False
    from flashinfer.fused_moe import BatchInvariantBf16Config

    return bool(BatchInvariantBf16Config.supported(device_sm))


@functools.lru_cache(maxsize=None)
def flashinfer_bi_supported(device_index: int, *kernels: str) -> bool:
    """Whether CUDA device ``device_index`` runs every FlashInfer batch-invariant
    kernel in ``kernels`` ("mm_bf16", "mm_mxfp8", "mxfp8_quantize", "moe_bf16",
    "softmax")."""
    if not is_flashinfer_available():
        return False
    if "moe_bf16" in kernels and not has_flashinfer_bi_moe_bf16():
        return False
    from flashinfer.batch_invariant import is_supported_device
    from flashinfer.batch_invariant.quantization.mx_api import MXFP8_QUANT_ARCHS
    from flashinfer.gemm.batch_invariant.api import MM_BF16_ARCHS, MM_MXFP8_ARCHS

    # Kernel -> FlashInfer's list of the compute capabilities it supports.
    archs_of = {
        "mm_bf16": MM_BF16_ARCHS,
        "mm_mxfp8": MM_MXFP8_ARCHS,
        # Also covers mxfp4_quantize(batch_invariant=True).
        "mxfp8_quantize": MXFP8_QUANT_ARCHS,
    }
    if "moe_bf16" in kernels:
        from flashinfer.fused_moe.batch_invariant.runner import (
            BatchInvariantMoeRunner,
        )

        archs_of["moe_bf16"] = BatchInvariantMoeRunner.ARCHS
    if "softmax" in kernels:
        try:
            from flashinfer.batch_invariant.sampling.api import LSE_ROW_ARCHS
        except ImportError:  # FlashInfer before 0.7.7
            return False
        archs_of["softmax"] = LSE_ROW_ARCHS
    device = torch.device("cuda", device_index)
    return all(is_supported_device(device, archs_of[kernel]) for kernel in kernels)
