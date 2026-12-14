"""Devices that FlashInfer's batch-invariant kernels support.

FlashInfer states the compute capabilities of each batch-invariant kernel next to
its API. SGLang reads those lists instead of copying them, so a GPU that FlashInfer
adds or drops reaches SGLang with the FlashInfer bump.
"""

from __future__ import annotations

import functools

import torch

from sglang.srt.utils.device import is_flashinfer_available


@functools.lru_cache(maxsize=None)
def flashinfer_bi_supported(device_index: int, *kernels: str) -> bool:
    """Whether CUDA device ``device_index`` runs every FlashInfer batch-invariant
    kernel in ``kernels`` ("mm_bf16", "mm_mxfp8", "mxfp8_quantize", "recurrent_kda")."""
    if not is_flashinfer_available():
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
    if "recurrent_kda" in kernels:
        from flashinfer.batch_invariant.kda.spec import KDA_ARCHS

        archs_of["recurrent_kda"] = KDA_ARCHS
    device = torch.device("cuda", device_index)
    return all(is_supported_device(device, archs_of[kernel]) for kernel in kernels)
