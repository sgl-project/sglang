"""Devices that FlashInfer's batch-invariant kernels support.

FlashInfer states the compute capabilities of each batch-invariant kernel next to
its API. SGLang reads those lists instead of copying them, so a GPU that FlashInfer
adds or drops reaches SGLang with the FlashInfer bump.
"""

from __future__ import annotations

import functools
import importlib

import torch

from sglang.srt.utils.device import is_flashinfer_available

# Kernel -> (module, name) of FlashInfer's list of the compute capabilities it supports.
_FLASHINFER_BI_ARCHS = {
    "mm_bf16": ("flashinfer.gemm.batch_invariant.api", "MM_BF16_ARCHS"),
    "mm_mxfp8": ("flashinfer.gemm.batch_invariant.api", "MM_MXFP8_ARCHS"),
    # Also covers mxfp4_quantize(batch_invariant=True).
    "mxfp8_quantize": (
        "flashinfer.batch_invariant.quantization.mx_api",
        "MXFP8_QUANT_ARCHS",
    ),
}


@functools.lru_cache(maxsize=None)
def flashinfer_bi_supported(device_index: int, *kernels: str) -> bool:
    """Whether CUDA device ``device_index`` runs every FlashInfer batch-invariant
    kernel in ``kernels`` (keys of ``_FLASHINFER_BI_ARCHS``)."""
    if not is_flashinfer_available():
        return False
    from flashinfer.batch_invariant import is_supported_device

    device = torch.device("cuda", device_index)
    for kernel in kernels:
        module, name = _FLASHINFER_BI_ARCHS[kernel]
        archs = getattr(importlib.import_module(module), name)
        if not is_supported_device(device, archs):
            return False
    return True
