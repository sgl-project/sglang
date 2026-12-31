"""Fused (Add +) GemmaRMSNorm + static NVFP4 swizzled quantization
and fused Gated RMSNorm (GDN) + static NVFP4 swizzled quantization for SM100+."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_BLOCK = 16


def _round_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def _rmsnorm_num_threads(hidden_size: int) -> int:
    blocks = hidden_size // _BLOCK
    for threads in (256, 128, 64, 32):
        if blocks >= threads:
            return threads
    return 32


@cache_once
def _gemma_rmsnorm_jit_module(hidden_size: int, num_threads: int) -> Module:
    args = make_cpp_args(hidden_size, num_threads, is_arch_support_pdl())
    return load_jit(
        "gemma_rmsnorm_nvfp4_quant",
        *args,
        cuda_files=["elementwise/rmsnorm_nvfp4_quant.cuh"],
        cuda_wrappers=[
            ("gemma", f"GemmaRmsNormNvfp4Quant<{args}, false, false>::run"),
            ("gemma_normed", f"GemmaRmsNormNvfp4Quant<{args}, false, true>::run"),
            ("add_gemma", f"GemmaRmsNormNvfp4Quant<{args}, true, false>::run"),
            ("add_gemma_normed", f"GemmaRmsNormNvfp4Quant<{args}, true, true>::run"),
        ],
    )


@cache_once
def _gated_rmsnorm_jit_module(num_heads: int, head_dim: int) -> Module:
    head_blocks = head_dim // _BLOCK
    num_threads = min(512, max(32, num_heads * head_blocks))
    # Ensure num_threads is a multiple of 32 and head_blocks.
    num_threads = ((num_threads + 31) // 32) * 32
    args = make_cpp_args(num_heads, head_dim, num_threads, is_arch_support_pdl())
    return load_jit(
        "gated_rmsnorm_nvfp4_quant",
        *args,
        cuda_files=["elementwise/rmsnorm_nvfp4_quant.cuh"],
        cuda_wrappers=[
            ("run", f"GatedRmsNormNvfp4Quant<{args}>::run"),
        ],
    )


def fused_gemma_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    global_scale: torch.Tensor,
    eps: float,
    *,
    residual: Optional[torch.Tensor] = None,
    return_normed: bool = False,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
    """Fused optional residual add + GemmaRMSNorm + NVFP4 swizzled quant.

    Returns ``((fp4, sf_swizzled), normed_bf16)`` where ``normed_bf16`` is ``None``
    unless ``return_normed=True``. When ``residual`` is provided, ``residual`` is
    updated in place (``residual += x``), matching ``gemma_fused_add_rmsnorm``.
    """
    m, hidden_size = x.shape
    sf_rows = _round_up(m, 128) if m > 0 else 0
    fp4 = torch.empty((m, hidden_size // 2), dtype=torch.uint8, device=x.device)
    sf = torch.empty(
        (sf_rows, hidden_size // _BLOCK), dtype=torch.uint8, device=x.device
    )
    normed = torch.empty_like(x) if return_normed else None
    if m == 0:
        return (fp4, sf), normed

    weight = weight.contiguous()
    global_scale = global_scale.reshape(1).contiguous()
    mod = _gemma_rmsnorm_jit_module(hidden_size, _rmsnorm_num_threads(hidden_size))
    prefix = "add_" if residual is not None else ""
    suffix = "_normed" if return_normed else ""
    fn = getattr(mod, f"{prefix}gemma{suffix}")
    fn(x, residual, weight, global_scale, normed, fp4, sf, float(eps))
    return (fp4, sf), normed


def fused_gated_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    global_scale: torch.Tensor,
    eps: float,
    *,
    num_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused per-head GDN gated RMSNorm (norm_before_gate=True, silu) + NVFP4 quant.

    ``x`` has shape ``[M, num_heads * head_dim]`` contiguous BF16. ``z`` may be
    contiguous ``[M, num_heads * head_dim]`` or 2D strided with contiguous last dim.
    """
    hidden_size = num_heads * head_dim
    x_2d = x.reshape(-1, hidden_size).contiguous()
    m = x_2d.shape[0]
    assert x_2d.dtype == torch.bfloat16 and head_dim == 128 and hidden_size % 64 == 0

    if z.dim() == 3:
        assert z.shape == (m, num_heads, head_dim) and z.stride(2) == 1
        assert z.stride(1) == head_dim
        z_row_stride = z.stride(0)
        z_2d = z.as_strided((m, hidden_size), (z_row_stride, 1))
    else:
        z_2d = z.reshape(m, hidden_size)
        if z_2d.stride(1) != 1:
            z_2d = z_2d.contiguous()
        z_row_stride = z_2d.stride(0)

    weight = weight.contiguous()
    global_scale = global_scale.reshape(1).contiguous()
    sf_rows = _round_up(m, 128) if m > 0 else 0
    fp4 = torch.empty((m, hidden_size // 2), dtype=torch.uint8, device=x_2d.device)
    sf = torch.empty(
        (sf_rows, hidden_size // _BLOCK), dtype=torch.uint8, device=x_2d.device
    )
    if m == 0:
        return fp4, sf

    mod = _gated_rmsnorm_jit_module(num_heads, head_dim)
    mod.run(x_2d, z_2d, weight, global_scale, fp4, sf, int(z_row_stride), float(eps))
    return fp4, sf
