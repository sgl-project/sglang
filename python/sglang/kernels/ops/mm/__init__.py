"""Multimodal input-processing kernels; implementations are imported lazily."""

from sglang.kernels.registry import register_kernel
from sglang.kernels.spec import CUDA_ONLY, KernelBackend, KernelSpec

__all__ = ["process"]


# Public entry points inventoried by logical operator group (RFC #29630).
register_kernel(
    KernelSpec(
        op="mm.resize_rgb",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.mm.process.resize:resize_rgb",
        capabilities=CUDA_ONLY,
    )
)
