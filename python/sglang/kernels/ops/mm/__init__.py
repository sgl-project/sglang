"""Multimodal input-processing kernels; implementations are imported lazily."""

from sglang.kernels.registry import _register_op
from sglang.kernels.spec import CUDA_ONLY, KernelBackend

__all__ = ["process"]


# Public entry points inventoried by logical operator group (RFC #29630).
_register_op(
    "mm.resize_rgb",
    KernelBackend.TRITON,
    module="process.resize",
    capabilities=CUDA_ONLY,
)
