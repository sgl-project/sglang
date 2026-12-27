"""FP32 residual update fused with an affine LayerNorm that returns BF16."""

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

# A row maps to one warp of 16-byte fp32 vectors, held in registers.
_ROW_ALIGN = 128
_MAX_WIDTH = 2048
_ROWS_PER_CTA = 4


@cache_once
def _jit_residual_layernorm_module(width: int) -> Module:
    if not can_use_residual_layernorm(width):
        raise RuntimeError(f"residual_layernorm does not support width {width}")
    args = make_cpp_args(width, _ROWS_PER_CTA, is_arch_support_pdl())
    return load_jit(
        "residual_layernorm",
        *args,
        cuda_files=["layernorm/residual_layernorm.cuh"],
        cuda_wrappers=[("residual_layernorm", f"residual_layernorm<{args}>")],
    )


def can_use_residual_layernorm(width: int) -> bool:
    return width % _ROW_ALIGN == 0 and 0 < width <= _MAX_WIDTH


def residual_layernorm(
    residual: torch.Tensor,
    delta: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Add BF16 ``delta`` to FP32 ``residual`` in place, then return its BF16 LayerNorm.

    ``residual`` and ``delta`` are contiguous ``[rows, width]``, and ``weight`` and
    ``bias`` are FP32 ``[width]``. All arithmetic is FP32 with one final rounding.
    """
    output = torch.empty_like(residual, dtype=torch.bfloat16)
    _jit_residual_layernorm_module(residual.shape[1]).residual_layernorm(
        residual, delta, weight, bias, output, float(eps)
    )
    return output
