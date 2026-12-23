"""Single-launch bit-exact GLM LoopLM SWA current-bank window builder."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm_at_least

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_swa_window_module(
    out_is_i64: bool, has_swa_map: bool, leading_in_range: bool
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("glm_loop_swa_window requires SM90+")
    params = (out_is_i64, has_swa_map, leading_in_range, is_arch_support_pdl())
    args = make_cpp_args(*params)
    return load_jit(
        "glm_loop_swa_window",
        *args,
        cuda_files=["attention/glm_loop_swa_window.cuh"],
        cuda_wrappers=[("run", f"GlmLoopSwaWindow<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def can_use_glm_loop_swa_window(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    dtype: torch.dtype,
    full_to_swa_map: Optional[torch.Tensor] = None,
) -> bool:
    """Whether inputs qualify for the single-launch SWA window kernel."""
    if (
        not req_to_token.is_cuda
        or not is_cuda_sm_at_least(9, req_to_token.device)
        or req_to_token.dtype != torch.int32
        or req_to_token.ndim != 2
        or req_to_token.stride(1) != 1
        or dtype not in (torch.int32, torch.int64)
    ):
        return False
    dev = req_to_token.device
    for t in (req_pool_indices, positions, out_cache_loc):
        if (
            not t.is_cuda
            or t.device != dev
            or t.ndim != 1
            or not t.is_contiguous()
            or t.dtype not in (torch.int32, torch.int64)
        ):
            return False
    if full_to_swa_map is not None:
        if (
            not full_to_swa_map.is_cuda
            or full_to_swa_map.device != dev
            or full_to_swa_map.ndim != 1
            or not full_to_swa_map.is_contiguous()
            or full_to_swa_map.dtype not in (torch.int32, torch.int64)
        ):
            return False
    return True


def build_glm_loop_swa_window(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    num_rows: int,
    window: int,
    tokens_per_req: int,
    dtype: torch.dtype,
    leading_in_range: bool,
    full_to_swa_map: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(slots, valid_rows, lengths)`` for GLM LoopLM current-bank SWA."""
    dev = req_to_token.device
    slots_out = torch.empty((num_rows, window), dtype=dtype, device=dev)
    valid_rows_out = torch.empty((num_rows,), dtype=torch.bool, device=dev)
    lengths_out = torch.empty((num_rows,), dtype=torch.int32, device=dev)
    if num_rows == 0 or window == 0:
        return slots_out, valid_rows_out, lengths_out
    _jit_swa_window_module(
        dtype == torch.int64, full_to_swa_map is not None, leading_in_range
    ).run(
        req_to_token,
        req_pool_indices,
        positions,
        out_cache_loc,
        full_to_swa_map,
        slots_out,
        valid_rows_out.view(torch.uint8),
        lengths_out,
        tokens_per_req,
    )
    return slots_out, valid_rows_out, lengths_out
