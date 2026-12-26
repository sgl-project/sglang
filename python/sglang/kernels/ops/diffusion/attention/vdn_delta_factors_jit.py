"""Fused VDN-H3 delta-rule factors: (I + A)^-1 folded into the transition and injection.

One CUDA/HIP kernel (block Gauss-Jordan inverse in registers + the two products) replaces the
cholesky / solve_triangular / GEMM chain of ``delta_factor_apply`` for the ``vdn_solve`` and
``vdn_scaled`` rules.  fp32, head_dim 128 only; SM80+ or gfx95x.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.arch.base import DeviceArch

HEAD_DIM = 128
_FLOAT4_BYTES = 16


def _is_gfx95(arch: DeviceArch) -> bool:
    return arch.hip is not None and arch.hip.gcn_arch.startswith("gfx95")


@cache_once
def _jit_vdn_delta_factors_module() -> Module:
    arch = current_arch()
    if arch.cuda is not None and arch.cuda.major < 8:
        raise RuntimeError(
            "vdn_delta_factors needs SM80 or later (2 x 70 KB shared memory per SM)"
        )
    if arch.hip is not None and not _is_gfx95(arch):
        raise RuntimeError(
            "vdn_delta_factors needs gfx95x on ROCm (68 KB of LDS per workgroup)"
        )
    return load_jit(
        "diffusion_vdn_delta_factors",
        cuda_files=["diffusion/vdn_delta_factors.cuh"],
        cuda_wrappers=[
            ("vdn_delta_factors", "vdn_delta_factors::VdnDeltaFactorsKernel::run")
        ],
    )


def _aligned(t: torch.Tensor) -> torch.Tensor:
    # the kernel loads float4; .contiguous() keeps a storage offset, a fresh allocation is aligned
    return t if t.data_ptr() % _FLOAT4_BYTES == 0 else t.clone()


def _fake_impl(
    A: torch.Tensor, B: torch.Tensor, alpha: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del alpha
    return torch.empty_like(A), torch.empty_like(B)


@register_custom_op(
    op_name="diffusion_vdn_delta_factors",
    mutates_args=[],
    fake_impl=_fake_impl,
)
def vdn_delta_factors(
    A: torch.Tensor, B: torch.Tensor, alpha: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(alpha[..., :, None] * inv(I + A), B @ inv(I + A))`` for fp32 ``[..., 128, 128]`` SPD ``A``.

    ``B`` has the shape of ``A``; ``alpha`` is ``[..., 128]``.  Same accuracy as the eager
    cholesky path (both are dominated by cond(I + A) in fp32).
    """
    A, B, alpha = _aligned(A), _aligned(B), _aligned(alpha)
    transition = torch.empty_like(A)
    injection = torch.empty_like(B)
    module = _jit_vdn_delta_factors_module()
    module.vdn_delta_factors(transition, injection, A, B, alpha)
    return transition, injection


@torch.compiler.assume_constant_result
@cache_once
def can_use_vdn_delta_factors(
    device: torch.device, dtype: torch.dtype, head_dim: int
) -> bool:
    """The register inverse is specialized to FP32, 128-wide heads on SM80+ or gfx95x."""
    if device.type != "cuda" or dtype is not torch.float32 or head_dim != HEAD_DIM:
        return False
    arch = current_arch()
    return arch.is_sm_at_least(8) or _is_gfx95(arch)


__all__ = [
    "can_use_vdn_delta_factors",
    "vdn_delta_factors",
]
