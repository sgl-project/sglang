"""JIT CUDA kernel for fusing index-K FP8 quantization and paged cache store."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_KEY_DTYPES = (torch.bfloat16, torch.float16)
_SUPPORTED_INDICES_DTYPES = (torch.int32, torch.int64)


def _is_valid_page_size(page_size: int) -> bool:
    return page_size > 0 and (page_size & (page_size - 1)) == 0


@cache_once
def _jit_dsa_fused_store_module(
    key_dtype: torch.dtype, indices_dtype: torch.dtype, page_size: int
) -> Module:
    if key_dtype not in _SUPPORTED_KEY_DTYPES:
        raise ValueError(
            f"Unsupported key_dtype {key_dtype}. Supported: bfloat16, float16"
        )
    if indices_dtype not in _SUPPORTED_INDICES_DTYPES:
        raise ValueError(
            f"Unsupported indices_dtype {indices_dtype}. Supported: int32, int64"
        )
    if not _is_valid_page_size(page_size):
        raise ValueError(f"page_size must be a positive power of 2, got {page_size}")
    args = make_cpp_args(key_dtype, indices_dtype, page_size, is_arch_support_pdl())
    return load_jit(
        "fused_store_index_k_cache",
        *args,
        cuda_files=["dsa/fused_store_index_cache.cuh"],
        cuda_wrappers=[
            (
                "fused_store_index_k_cache",
                f"FusedStoreCacheIndexerKernel<{args}>::run",
            )
        ],
    )


@cache_once
def can_use_dsa_fused_store(
    key_dtype: torch.dtype, indices_dtype: torch.dtype, page_size: int
) -> bool:
    """Return True if the CUDA JIT fused index-K store kernel supports this
    configuration, prebuilding the module before CUDA-graph capture."""
    if (
        current_arch().cuda is None
        or key_dtype not in _SUPPORTED_KEY_DTYPES
        or indices_dtype not in _SUPPORTED_INDICES_DTYPES
        or not _is_valid_page_size(page_size)
    ):
        return False
    _jit_dsa_fused_store_module(key_dtype, indices_dtype, page_size)
    return True


@debug_kernel_api
def fused_store_index_k_cache(
    key: torch.Tensor,
    index_k_with_scale: torch.Tensor,
    out_cache_loc: torch.Tensor,
    page_size: int = 64,
    dcp_size: int = 1,
    dcp_rank: int = 0,
) -> None:
    """Quantize key (num_tokens, 128) to FP8 E4M3 + FP32 scale and write into paged index-K cache.

    key:                 (num_tokens, 128) contiguous bf16/fp16
    index_k_with_scale:  (num_pages, page_size * 132) uint8; rows may be strided
                         and are written in place
    out_cache_loc:       (num_tokens,) contiguous int32/int64 token slots
    dcp_size, dcp_rank:  under DCP, out_cache_loc holds widened slots; only this
                         rank's own slots are stored, at slot // dcp_size
    """
    module = _jit_dsa_fused_store_module(key.dtype, out_cache_loc.dtype, page_size)
    module.fused_store_index_k_cache(
        key, index_k_with_scale, out_cache_loc, dcp_size, dcp_rank
    )
