from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


@cache_once
def _jit_module() -> Module:
    if not is_supported_arch():
        raise RuntimeError("mxfp8_quant_dual requires SM100 or SM103")
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "mxfp8_quant_dual",
        *args,
        cuda_files=["gemm/mxfp8_quant_dual.cuh"],
        cuda_wrappers=[("run", f"mxfp8_quant_dual<{args}>")],
        extra_cuda_cflags=["-O3"],
    )


def can_use_mxfp8_quant_dual(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and is_supported_arch()
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.is_contiguous()
        and x.shape[0] > 0
        and x.shape[1] >= 128
        and x.shape[1] % 128 == 0
        and x.data_ptr() % 16 == 0
    )


def mxfp8_quant_dual(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    padded_rows = ((m + 127) // 128) * 128
    n_col_blocks = k // 128
    q_out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales_linear = torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
    scales_swizzled = torch.empty(
        padded_rows * n_col_blocks * 4, dtype=torch.uint8, device=x.device
    )
    _jit_module().run(x, q_out, scales_linear, scales_swizzled)
    return q_out, scales_linear, scales_swizzled
