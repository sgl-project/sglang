"""Multimodal input-processing kernels; implementations are imported lazily."""

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

__all__ = ["process"]


# Public entry points inventoried by logical operator group (RFC #29630).
register_op(
    "mm.resize_rgb", KernelBackend.TRITON, spec.CUDA_ONLY, module="process.resize"
)
register_op(
    "mm.patch_embed",
    KernelBackend.TORCH,
    frozenset({CapabilityRequirement.NPU}),
    module="patch_embed",
)
