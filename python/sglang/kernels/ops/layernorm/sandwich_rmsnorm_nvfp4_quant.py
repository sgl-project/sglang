# SPDX-License-Identifier: Apache-2.0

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
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_BLOCK = 16


def _select_launch(hidden_size: int) -> tuple[int, int]:
    if hidden_size <= 0 or hidden_size % 64 != 0:
        raise ValueError(
            "sandwich_rmsnorm_nvfp4_quant requires hidden_size > 0 and divisible by 64, "
            f"got {hidden_size}"
        )
    blocks = hidden_size // _BLOCK
    if blocks <= 256:
        return 256, 1
    if blocks <= 512:
        return 512, 1
    if blocks <= 1024:
        return 256, 4
    return 256, 0


@cache_once
def _jit_module_for_config(num_threads: int, packs: int) -> Module:
    if not current_arch().is_sm_at_least(10):
        raise RuntimeError(
            "sandwich_rmsnorm_nvfp4_quant requires CUDA SM100+ (Blackwell or newer)"
        )
    args = make_cpp_args(num_threads, packs, is_arch_support_pdl())
    return load_jit(
        "sandwich_rmsnorm_nvfp4_quant",
        *args,
        cuda_files=["layernorm/sandwich_rmsnorm_nvfp4_quant.cuh"],
        cuda_wrappers=[("run", f"SandwichRMSNormNvfp4Kernel<{args}>::run")],
    )


@cache_once
def _jit_module(hidden_size: int) -> Module:
    num_threads, packs = _select_launch(hidden_size)
    return _jit_module_for_config(num_threads, packs)


@debug_kernel_api
def sandwich_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    global_scale: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse post-norm, residual add, pre-norm, and static-scale NVFP4 quantization.

    Computes ``residual_out = bf16(residual + bf16(rmsnorm(x, post_weight, post_eps)))``
    and quantizes ``bf16(rmsnorm(residual_out, pre_weight, pre_eps))`` into packed E2M1
    NVFP4 with CUTLASS 128x4 swizzled E4M3 block scales (padded tail rows zeroed).

    Coverage: CUDA SM100+ (Blackwell), BF16 2-D inputs ``[M, H]`` with ``H > 0`` and
    ``H % 64 == 0`` (contiguous along dim -1, 16-byte aligned), contiguous BF16
    weights ``[H]``, and a single-element FP32 CUDA ``global_scale``.

    Returns ``(x_fp4, x_scale, residual_out)`` where ``x_fp4`` is ``[M, H // 2]``
    uint8, ``x_scale`` is ``[ceil(M / 128) * 128, H // 16]`` uint8 (128x4 swizzled),
    and ``residual_out`` is ``[M, H]`` bfloat16.
    """
    m, hidden_size = x.shape
    module = _jit_module(hidden_size)
    padded_m = ((m + 127) // 128) * 128
    device = x.device
    fp4_out = torch.empty((m, hidden_size // 2), dtype=torch.uint8, device=device)
    sf_out = torch.empty(
        (padded_m, hidden_size // _BLOCK), dtype=torch.uint8, device=device
    )
    residual_out = torch.empty_like(x, memory_format=torch.contiguous_format)

    module.run(
        x,
        residual,
        post_weight,
        pre_weight,
        global_scale,
        fp4_out,
        sf_out,
        residual_out,
        float(post_eps),
        float(pre_eps),
    )
    return fp4_out, sf_out, residual_out
