# SPDX-License-Identifier: Apache-2.0
"""Explicit control of the two approximate numerics PyTorch enables by default.

``torch.backends.cudnn.allow_tf32`` truncates fp32 convolution inputs to 10
mantissa bits, and
``torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction`` lets a
bf16 GEMM accumulate split-K partials below fp32. Both change what is
computed, so both sit at the ``high`` tier of ``QUALITY_LEVELS`` while the
runtime serves ``exact`` and ``lossless`` requests through the same process.

They cannot follow the request: they are process-global and a server mixes
tiers across concurrent batches. The runtime therefore sets them once per
worker from the server args and states the result, so a tier's numerical
contract is auditable instead of inherited from whichever PyTorch build is
installed.

The defaults keep PyTorch's own values. Turning TF32 off makes fp32
convolutions -- the VAE decoders that default to ``vae_precision="fp32"`` --
run on fp32 CUDA cores rather than tensor cores, so flipping the default would
slow the exact tier down. A deployment that needs the strict contract sets
both to false and pays that cost knowingly.
"""

from __future__ import annotations

import torch

from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# torch 2.15 routes these to its vendored quack CuTeDSL kernel on SM90/SM100/SM12x.
_TORCH_NATIVE_RMS_NORM_OPS = ["_fused_rms_norm", "_fused_rms_norm_backward"]


def uses_aten_rms_norm() -> bool:
    """Query at module construction, not in the denoise loop or CUDA graph."""
    try:
        from torch.backends.python_native import (
            get_dsl_operations,
            is_operation_disabled,
        )
    except ImportError:
        return True
    op = _TORCH_NATIVE_RMS_NORM_OPS[0]
    return is_operation_disabled(op) or op not in get_dsl_operations("cutedsl")


def _pin_aten_rms_norm() -> None:
    """Keep F.rms_norm on aten's kernel instead of torch's native DSL override.

    The override rounds a few outputs per million differently and compiles once
    per hidden size on first use, so exact outputs would depend on the torch build.
    """
    try:
        from torch._native import registry
    except ImportError:
        return
    deregister = getattr(registry, "deregister_op_overrides", None)
    if deregister is None:
        return
    try:
        deregister(disable_op_symbols=_TORCH_NATIVE_RMS_NORM_OPS)
    except Exception as exc:
        logger.warning_once("Could not pin aten rms_norm: %s", exc)


def apply_numerics_policy(
    *, allow_cudnn_tf32: bool, allow_bf16_reduced_precision_reduction: bool
) -> None:
    """Set both approximate-numerics switches and log what this worker runs."""
    if not (current_platform.is_cuda() or current_platform.is_rocm()):
        return

    torch.backends.cudnn.allow_tf32 = allow_cudnn_tf32
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
        allow_bf16_reduced_precision_reduction
    )
    if current_platform.is_cuda():
        _pin_aten_rms_norm()
    approximate = [
        name
        for name, enabled in (
            ("cudnn TF32", allow_cudnn_tf32),
            (
                "bf16 reduced-precision reduction",
                allow_bf16_reduced_precision_reduction,
            ),
        )
        if enabled
    ]
    if approximate:
        logger.info_once(
            "Numerics policy: %s enabled. These lower precision below the "
            "reference, so quality='exact' is bit-reproducible on this server "
            "but not free of approximate library defaults. Pass "
            "--allow-cudnn-tf32 false --allow-bf16-reduced-precision-reduction "
            "false for the strict contract (slower fp32 convolutions).",
            " and ".join(approximate),
        )
    else:
        logger.info_once(
            "Numerics policy: cudnn TF32 and bf16 reduced-precision reduction "
            "are both disabled; fp32 and bf16 math keeps reference precision."
        )
