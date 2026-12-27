from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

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
def _jit_silu_mul_mxfp8_module(use_pdl: bool) -> Module:
    args = make_cpp_args(use_pdl)
    return load_jit(
        "silu_mul_mxfp8",
        *args,
        cuda_files=["elementwise/silu_mul_mxfp8.cuh"],
        cuda_wrappers=[("run", f"silu_mul_mxfp8<{args}>")],
    )


def can_use_silu_mul_mxfp8_cuda(hidden: torch.Tensor) -> bool:
    return bool(
        hidden.is_cuda
        and hidden.ndim == 2
        and hidden.dtype == torch.bfloat16
        and hidden.stride(-1) == 1
        and hidden.stride(0) % 8 == 0
        and hidden.shape[-1] % 64 == 0
        and not torch.compiler.is_compiling()
    )


def silu_mul_mxfp8_cuda(hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, twice = hidden.shape
    k = twice // 2
    n_col_blocks = ((k // 32) + 3) // 4
    padded_rows = ((rows + 127) // 128) * 128
    q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=hidden.device)
    scales = torch.empty(
        padded_rows * n_col_blocks * 4, dtype=torch.uint8, device=hidden.device
    )
    if rows == 0:
        return q, scales
    _jit_silu_mul_mxfp8_module(is_arch_support_pdl()).run(hidden, q, scales)
    return q, scales


__all__ = [
    "can_use_silu_mul_mxfp8_cuda",
    "silu_mul_mxfp8_cuda",
]
