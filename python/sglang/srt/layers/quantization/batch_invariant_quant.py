"""FlashInfer's batch-invariant kernels under the deterministic mode.

Under ``--enable-deterministic-inference`` (and the batch-invariant mode it
turns on) the activation quantizers and the dense MXFP8, per-tensor FP8 and
NVFP4 GEMMs run FlashInfer's batch-invariant kernels (``batch_invariant=True``):
a row's bits do not depend on the batch it is in. The switch depends on the
mode, the opt-out ``SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS`` and the
device only, never on a shape or on M: SGLang mirrors none of FlashInfer's shape
limits. An input outside the kernels' contract raises FlashInfer's
``BatchInvariantUnsupportedError`` before any launch, at first use (the server's
warm-up or graph capture in practice); the opt-out restores the previous kernels.
"""

from __future__ import annotations

import torch

from sglang.srt.batch_invariant_ops.flashinfer_support import flashinfer_bi_supported
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.mxfp8_input import (
    batch_invariant_or_deterministic,
)

# The quantizer gate also selects the batch-invariant MXFP8 GEMM, so it needs both lists.
_MXFP8_KERNELS = ("mxfp8_quantize", "mm_mxfp8")


def flashinfer_bi_quant_supported(device_index: int) -> bool:
    return flashinfer_bi_supported(device_index, *_MXFP8_KERNELS)


def _flashinfer_bi_device_ok(device: torch.device, *kernels: str) -> bool:
    if not envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.get():
        return False
    if device.type != "cuda":
        return False
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    return flashinfer_bi_supported(index, *kernels)


def flashinfer_bi_quant_device_ok(device: torch.device) -> bool:
    """The device side of `use_flashinfer_bi_quantizers`: the opt-out
    ``SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS=0`` is not set and ``device`` is a
    CUDA device the batch-invariant kernels cover."""
    return _flashinfer_bi_device_ok(device, *_MXFP8_KERNELS)


def use_flashinfer_bi_quantizers(device: torch.device) -> bool:
    """Whether activation quantization on ``device`` runs FlashInfer's
    batch-invariant kernels: the deterministic mode is on and
    `flashinfer_bi_quant_device_ok`. Depends on the device only, never on M."""
    return batch_invariant_or_deterministic() and flashinfer_bi_quant_device_ok(device)


def use_flashinfer_bi_gemm(device: torch.device, kernel: str) -> bool:
    """Whether the dense GEMM ``kernel`` ("bmm_fp8", "mm_fp4") on ``device`` runs
    FlashInfer's batch-invariant kernel: the deterministic mode is on, the opt-out
    is not set and FlashInfer covers the device. Depends on the device only, never
    on M."""
    return batch_invariant_or_deterministic() and _flashinfer_bi_device_ok(
        device, kernel
    )
