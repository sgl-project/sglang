"""Single-launch bit-exact MRoPE per-token cos/sin row gather (+ optional arange indices)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple, Union

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_CACHE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)


@cache_once
def _jit_mrope_cos_sin_rows_module(
    cache_dtype: torch.dtype, write_indices: bool
) -> Module:
    params = (cache_dtype, write_indices, is_arch_support_pdl())
    args = make_cpp_args(*params)
    return load_jit(
        "mrope_cos_sin_rows",
        *args,
        cuda_files=["attention/mrope_cos_sin_rows.cuh"],
        cuda_wrappers=[("run", f"MRopeCosSinRows<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def can_use_mrope_cos_sin_rows(
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    row_axes: Optional[torch.Tensor],
) -> bool:
    """Whether inputs qualify for the single-launch PDL MRoPE row-gather kernel."""
    if (
        row_axes is None
        or not cos_sin_cache.is_cuda
        or not positions.is_cuda
        or not row_axes.is_cuda
    ):
        return False
    dev = cos_sin_cache.device
    if positions.device != dev or row_axes.device != dev:
        return False
    if (
        cos_sin_cache.dtype not in _SUPPORTED_CACHE_DTYPES
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.stride(1) != 1
    ):
        return False
    if (
        positions.dtype not in _SUPPORTED_INDEX_DTYPES
        or positions.ndim != 2
        or positions.shape[0] != 3
        or positions.stride(1) != 1
    ):
        return False
    if (
        row_axes.dtype not in _SUPPORTED_INDEX_DTYPES
        or row_axes.ndim != 1
        or not row_axes.is_contiguous()
        or row_axes.shape[0] != cos_sin_cache.shape[1]
    ):
        return False
    return True


def mrope_cos_sin_rows(
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    row_axes: torch.Tensor,
    *,
    return_indices: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Gather ``[tokens, rotary_dim]`` fp32 cos/sin rows (and optional ``arange(tokens)``)."""
    num_tokens = positions.shape[1]
    rotary_dim = cos_sin_cache.shape[1]
    dev = cos_sin_cache.device
    rows_out = torch.empty((num_tokens, rotary_dim), dtype=torch.float32, device=dev)
    pos_indices_out = (
        torch.empty((num_tokens,), dtype=torch.int64, device=dev)
        if return_indices
        else None
    )
    if num_tokens > 0 and rotary_dim > 0:
        _jit_mrope_cos_sin_rows_module(cos_sin_cache.dtype, return_indices).run(
            cos_sin_cache,
            positions,
            row_axes,
            rows_out,
            pos_indices_out,
        )
    if return_indices:
        return rows_out, pos_indices_out
    return rows_out
