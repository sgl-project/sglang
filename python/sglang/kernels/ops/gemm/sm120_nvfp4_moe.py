from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_M = 4
_NUM_EXPERTS = 512
_HIDDEN_SIZE = 1024
_INTERMEDIATE_SIZE = 2688
_TOP_K = 22


@cache_once
def _mtp_module(pair_layout: bool = False) -> Module:
    if not current_arch().is_sm(12, 0):
        raise RuntimeError("nvfp4_moe_mtp_mma requires CUDA SM120")
    args = make_cpp_args(
        _INTERMEDIATE_SIZE,
        _HIDDEN_SIZE,
        _HIDDEN_SIZE,
        _INTERMEDIATE_SIZE,
        _TOP_K,
        False,
        pair_layout,
    )
    return load_jit(
        "sm120_nvfp4_moe_mtp_mma",
        *args,
        cuda_files=["gemm/sm120_nvfp4_moe_mtp_mma.cuh"],
        cuda_wrappers=[("run", f"sglang::Sm120Nvfp4MoeMtpMma<{args}>::run")],
    )


def use_nvfp4_moe_mtp_mma(
    m: int,
    hidden_size: int,
    w13_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> bool:
    """Whether nvfp4_moe_mtp_mma supports this MoE shape and dtype."""
    return (
        1 <= m <= _MAX_M
        and hidden_size == _HIDDEN_SIZE
        and dtype == output_dtype == torch.bfloat16
        and w13_shape == (_NUM_EXPERTS, _INTERMEDIATE_SIZE, _HIDDEN_SIZE // 2)
        and w2_shape == (_NUM_EXPERTS, _HIDDEN_SIZE, _INTERMEDIATE_SIZE // 2)
        and top_k == _TOP_K
    )


def nvfp4_moe_mtp_mma(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    ids: torch.Tensor,
    routing: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    pair_layout: bool = False,
) -> torch.Tensor:
    module = _mtp_module(pair_layout)
    m = x.shape[0]
    if out is None:
        out = torch.empty((m, _HIDDEN_SIZE), dtype=torch.bfloat16, device=x.device)
    z = torch.empty(
        m * _TOP_K * _INTERMEDIATE_SIZE // 8, dtype=torch.int32, device=x.device
    )
    zs = torch.empty(
        m * _TOP_K * _INTERMEDIATE_SIZE // 16, dtype=torch.uint8, device=x.device
    )
    partial = torch.empty(
        m * _TOP_K * _HIDDEN_SIZE, dtype=torch.bfloat16, device=x.device
    )
    module.run(
        x,
        w1.view(torch.uint8),
        s1.view(torch.uint8).view(-1),
        w2.view(torch.uint8),
        s2.view(torch.uint8).view(-1),
        a1.view(-1),
        a2.view(-1),
        g1.view(-1),
        g2.view(-1),
        ids,
        routing,
        z,
        zs,
        partial,
        out,
    )
    return out


@cache_once
def _transpose_module(rows: int, cols: int) -> Module:
    if rows <= 0 or cols <= 0 or rows % 4 != 0 or cols % 4 != 0:
        raise ValueError(
            f"nvfp4_weight_transpose requires positive multiples of 4, got ({rows}, {cols})"
        )
    return load_jit(
        "sm120_nvfp4_weight_transpose",
        rows,
        cols,
        cuda_files=["gemm/sm120_nvfp4_weight_transpose.cuh"],
        cuda_wrappers=[("run", f"sglang::Nvfp4WeightTranspose<{rows},{cols}>::run")],
    )
