"""DSA only. Indexer K kernels (JIT)."""

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

_CUDA_FILE = "deepseek_v32/indexer_k.cuh"


def _rope_suffix(hadamard: bool, neox_style: bool) -> str:
    return ("_hadamard" if hadamard else "") + ("_neox" if neox_style else "")


@cache_once
def _jit_k_indexer_norm_rope_module(
    dtype: torch.dtype, hadamard: bool, neox_style: bool
):
    args = make_cpp_args(dtype, is_arch_support_pdl(), hadamard, neox_style)
    return load_jit(
        "dpsk_v32_k_indexer_norm_rope" + _rope_suffix(hadamard, neox_style),
        *args,
        cuda_files=[_CUDA_FILE],
        cuda_wrappers=[
            ("forward", f"FusedKIndexerNormRopeKernel<{args}>::forward"),
        ],
    )


@cache_once
def _jit_k_indexer_norm_rope_store_module(
    dtype: torch.dtype, page_size: int, hadamard: bool, neox_style: bool
):
    args = make_cpp_args(dtype, is_arch_support_pdl(), page_size, hadamard, neox_style)
    return load_jit(
        f"dpsk_v32_k_indexer_norm_rope_store_p{page_size}"
        + _rope_suffix(hadamard, neox_style),
        *args,
        cuda_files=[_CUDA_FILE],
        cuda_wrappers=[
            ("forward", f"FusedKIndexerNormRopeStoreKernel<{args}>::forward"),
        ],
    )


def fused_k_indexer_norm_rope(
    k_input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    hadamard: bool = False,
    neox_style: bool = False,
) -> torch.Tensor:
    """Indexer K: LayerNorm + RoPE on leading dims (+ 128-pt Hadamard) -> bf16.
    CUDA only."""
    # k_input may be a non-contiguous wk slice; output is always contiguous.
    k_out = torch.empty(k_input.shape, dtype=k_input.dtype, device=k_input.device)
    module = _jit_k_indexer_norm_rope_module(k_input.dtype, hadamard, neox_style)
    module.forward(
        k_input,
        k_out,
        weight,
        bias,
        cos_sin_cache,
        positions,
        float(eps),
    )
    return k_out


def fused_k_indexer_norm_rope_store(
    k_input: torch.Tensor,
    cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    page_size: int,
    *,
    hadamard: bool = False,
    neox_style: bool = False,
) -> None:
    """Indexer K + fused store: LayerNorm + RoPE on leading dims (+ Hadamard) +
    fp8 act-quant + paged index-k cache write, in one launch. CUDA only.

    ``cache`` is (num_pages, 132 * page_size) uint8 with one row per page; its
    rows may be strided, and the kernel follows ``cache.stride(0)``."""
    if not out_cache_loc.is_contiguous():
        out_cache_loc = out_cache_loc.contiguous()
    module = _jit_k_indexer_norm_rope_store_module(
        k_input.dtype, page_size, hadamard, neox_style
    )
    module.forward(
        k_input,
        cache,
        out_cache_loc,
        weight,
        bias,
        cos_sin_cache,
        positions,
        float(eps),
    )

@cache_once
def _jit_k_indexer_norm_rope_store_fp4_module(
    dtype: torch.dtype, page_size: int, hadamard: bool, neox_style: bool
):
    args = make_cpp_args(dtype, is_arch_support_pdl(), page_size, hadamard, neox_style)
    return load_jit(
        f"dpsk_v32_k_indexer_norm_rope_store_fp4_p{page_size}"
        + _rope_suffix(hadamard, neox_style),
        *args,
        cuda_files=[_CUDA_FILE],
        cuda_wrappers=[
            ("forward", f"FusedKIndexerNormRopeStoreFp4Kernel<{args}>::forward"),
        ],
    )


def fused_k_indexer_norm_rope_store_fp4(
    k_input: torch.Tensor,
    cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    page_size: int,
    *,
    hadamard: bool = False,
    neox_style: bool = False,
) -> None:
    """FP4 indexer K + fused store: LayerNorm + RoPE (+ Hadamard) + E2M1 RNE
    quant + 68-byte paged index-k cache write, in one launch. CUDA only."""
    if not out_cache_loc.is_contiguous():
        out_cache_loc = out_cache_loc.contiguous()
    module = _jit_k_indexer_norm_rope_store_fp4_module(
        k_input.dtype, page_size, hadamard, neox_style
    )
    module.forward(
        k_input,
        cache,
        out_cache_loc,
        weight,
        bias,
        cos_sin_cache,
        positions,
        float(eps),
    )
