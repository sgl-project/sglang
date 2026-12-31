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

_KERNEL_NAME = "mxfp8_quantize_swizzled"
_CUDA_MAX_GRID_X = (1 << 31) - 1
_CUDA_MAX_GRID_Y = 65535
_BLOCK_THREADS = 256
_V32_MIN_ROWS = 512
_MAX_K_V8 = _CUDA_MAX_GRID_Y * _BLOCK_THREADS * 8
_MAX_K_V32 = _CUDA_MAX_GRID_Y * _BLOCK_THREADS * 32


def _max_supported_k(num_tokens: int) -> int:
    return _MAX_K_V32 if num_tokens >= _V32_MIN_ROWS else _MAX_K_V8


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


def empty_mxfp8_swizzled(
    rows: int, k: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=device)
    padded_rows = ((rows + 127) // 128) * 128
    n_col_blocks = ((k // 32) + 3) // 4
    scales = torch.empty(
        (padded_rows * n_col_blocks * 4,), dtype=torch.uint8, device=device
    )
    return q, scales


def can_use_mxfp8_quantize_swizzled(
    input: torch.Tensor, is_sf_swizzled_layout: bool, alignment: int
) -> bool:
    if (
        not is_sf_swizzled_layout
        or not input.is_cuda
        or not is_supported_arch()
        or input.dtype != torch.bfloat16
        or input.ndim != 2
        or not input.is_contiguous()
        or alignment not in (32, 64, 128)
        or input.data_ptr() % 16 != 0
    ):
        return False
    m, k = input.shape
    return 0 < m <= _CUDA_MAX_GRID_X and 0 < k <= _max_supported_k(m) and k % 128 == 0


@cache_once
def _jit_module() -> Module:
    if not is_supported_arch():
        raise RuntimeError("mxfp8_quantize_swizzled requires SM100 or SM103")
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        _KERNEL_NAME,
        *args,
        cuda_files=["elementwise/mxfp8_quantize_swizzled.cuh"],
        cuda_wrappers=[("run", f"mxfp8_quantize_swizzled<{args}>")],
    )


def mxfp8_quantize_swizzled(
    input: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if input.ndim != 2:
        raise ValueError(f"Expected 2D input tensor, got ndim={input.ndim}")
    m, k = input.shape
    if not (
        0 <= m <= _CUDA_MAX_GRID_X and 0 < k <= _max_supported_k(m) and k % 128 == 0
    ):
        raise ValueError(f"Unsupported mxfp8_quantize_swizzled shape: {(m, k)}")
    mod = _jit_module()
    out, scales = empty_mxfp8_swizzled(m, k, input.device)
    mod.run(input, out, scales)
    return out, scales
