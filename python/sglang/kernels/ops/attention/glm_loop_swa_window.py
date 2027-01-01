"""Single-launch bit-exact GLM LoopLM SWA current-bank window builder."""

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


@cache_once
def _jit_swa_window_module(
    out_is_i64: bool, has_swa_map: bool, leading_in_range: bool
) -> Module:
    if not current_arch().is_sm_at_least(9):
        raise RuntimeError("glm_loop_swa_window requires SM90+")
    args = make_cpp_args(
        out_is_i64, has_swa_map, leading_in_range, is_arch_support_pdl()
    )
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
        or not current_arch().is_sm_at_least(9)
        or req_to_token.dtype != torch.int32
        or req_to_token.ndim != 2
        or req_to_token.stride(1) != 1
        or dtype not in (torch.int32, torch.int64)
    ):
        return False
    tensors = (req_pool_indices, positions, out_cache_loc) + (
        () if full_to_swa_map is None else (full_to_swa_map,)
    )
    return all(
        t.device == req_to_token.device
        and t.ndim == 1
        and t.is_contiguous()
        and t.dtype in (torch.int32, torch.int64)
        for t in tensors
    )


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
