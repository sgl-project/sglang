from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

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

_SM100_SMALL_M_PUSH_CONFIGS_LE8: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (6144, 2048): (8, 8, 2, 1),
}

_SM100_SMALL_M_PUSH_CONFIGS_LE16: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (6144, 2048): (16, 8, 2, 1),
}

_SM100_SMALL_M_PUSH_CONFIGS_LE32: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (6144, 2048): (32, 8, 1, 1),
}

_SM100_SMALL_M_PUSH_CONFIGS_LE64: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (6144, 2048): (64, 6, 1, 1),
}


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


def select_mxfp8_small_m_push_config(
    m: int, n: int, k: int
) -> Optional[Tuple[int, int, int, int]]:
    if k % 128 != 0 or n % 128 != 0 or m <= 0:
        return None
    if m <= 8:
        return _SM100_SMALL_M_PUSH_CONFIGS_LE8.get((n, k))
    if m <= 16:
        return _SM100_SMALL_M_PUSH_CONFIGS_LE16.get((n, k))
    if m <= 32:
        return _SM100_SMALL_M_PUSH_CONFIGS_LE32.get((n, k))
    if m <= 64:
        return _SM100_SMALL_M_PUSH_CONFIGS_LE64.get((n, k))
    return None


@cache_once
def _jit_push_module(
    tok: int,
    stages: int,
    split_k: int,
    world_size: int,
    min_blocks: int,
    two_shot: bool = False,
) -> Module:
    if not is_supported_arch():
        raise RuntimeError("mxfp8_small_m_gemm_push_sm100 requires SM100 or SM103")
    extra = (True,) if two_shot else ()
    args = make_cpp_args(
        tok, stages, split_k, is_arch_support_pdl(), world_size, min_blocks, *extra
    )
    return load_jit(
        "mxfp8_small_m_gemm_push_sm100",
        *args,
        cuda_files=["gemm/mxfp8_small_m_gemm_push_sm100.cuh"],
        cuda_wrappers=[("run", f"mxfp8_small_m_gemm_push<{args}>")],
    )


def mxfp8_small_m_gemm_push_sm100(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    comm,
    world_size: int,
    out: torch.Tensor | None = None,
    *,
    tok: int = 8,
    stages: int = 4,
    split_k: int = 2,
    min_blocks: int = 1,
    two_shot: bool = False,
) -> torch.Tensor:
    m = x.shape[0]
    n = w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _jit_push_module(tok, stages, split_k, world_size, min_blocks, two_shot).run(
        comm,
        out,
        x,
        x_scale.view(torch.uint8).reshape(-1),
        w,
        w_scale.view(torch.uint8).reshape(-1),
    )
    return out
