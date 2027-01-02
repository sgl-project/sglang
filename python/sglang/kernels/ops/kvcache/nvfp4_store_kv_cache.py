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

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module(head_dim: int) -> Module:
    if not current_arch().is_sm(12, 0):
        raise RuntimeError("nvfp4_store_kv_cache requires SM120")
    args = make_cpp_args(head_dim, is_arch_support_pdl())
    return load_jit(
        "nvfp4_store_kv_cache",
        *args,
        cuda_files=["kvcache/nvfp4_store_kv_cache.cuh"],
        cuda_wrappers=[("nvfp4_store_kv_cache", f"nvfp4_store_kv_cache<{args}>")],
    )


def nvfp4_store_kv_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    k_scale_dst: torch.Tensor,
    v_scale_dst: torch.Tensor,
    k_global_scale: torch.Tensor,
    v_global_scale: torch.Tensor,
    *,
    reserved_skip_index: int = -1,
) -> None:
    """Quantize SM120 BF16 K/V heads into non-overlapping linear NVFP4 cache slots.

    Live physical slots in ``loc`` must be unique; pass a nonnegative
    ``reserved_skip_index`` (typically 0 for CUDA-graph padding) to suppress
    writes to a shared dummy slot. Matches ``flashinfer.nvfp4_kv_quantize`` plus
    linear scatter byte-for-byte on finite BF16 inputs and positive finite scales.
    """
    if k.shape[0] == 0:
        return

    _jit_module(k.shape[-1]).nvfp4_store_kv_cache(
        k,
        v,
        loc,
        k_dst.view(torch.uint8),
        v_dst.view(torch.uint8),
        k_scale_dst.view(torch.uint8),
        v_scale_dst.view(torch.uint8),
        k_global_scale.view(1),
        v_global_scale.view(1),
        reserved_skip_index,
    )
