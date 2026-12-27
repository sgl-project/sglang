"""Gated residual update and modulated RMS norm in one launch (csrc/diffusion/residual_ada_rmsnorm.cuh)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def build_residual_ada_rmsnorm(width: int, out_dtype: torch.dtype) -> Module:
    args = make_cpp_args(width, out_dtype, is_arch_support_pdl())
    return load_jit(
        "residual_ada_rmsnorm",
        str(width),
        str(out_dtype).removeprefix("torch."),
        str(int(is_arch_support_pdl())),
        cuda_files=["diffusion/residual_ada_rmsnorm.cuh"],
        cuda_wrappers=[("run", f"residual_ada_rmsnorm<{args}>")],
    )


def residual_ada_rmsnorm(
    hidden: torch.Tensor,
    gain: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    branch: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``hidden += branch * gate`` in place (FP32), then ``rms_normalize(hidden) * gain + shift``.

    ``hidden`` is ``[M, H]`` FP32, ``branch`` ``[M, H]`` BF16, the modulation vectors ``[H]`` FP32.
    ``out_dtype`` is BF16 or FP32. ``gain`` carries the norm weight and the modulation scale. ``H`` is a multiple of 1024.
    """
    out = torch.empty_like(hidden, dtype=out_dtype)
    build_residual_ada_rmsnorm(hidden.shape[1], out_dtype).run(
        hidden, branch, gate, gain, shift, out, eps
    )
    return out
