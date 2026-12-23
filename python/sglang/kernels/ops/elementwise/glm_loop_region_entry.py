"""Single-launch fused GLM LoopLM region-entry kernel (fold + blend + damp_beta + clone)."""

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
def _jit_region_entry_module(
    has_residual: bool, do_blend: bool, do_gate: bool
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("glm_loop_region_entry requires SM90+")
    params = (has_residual, do_blend, do_gate, is_arch_support_pdl())
    args = make_cpp_args(*params)
    return load_jit(
        "glm_loop_region_entry",
        *args,
        cuda_files=["elementwise/glm_loop_region_entry.cuh"],
        cuda_wrappers=[("run", f"GlmLoopRegionEntry<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def can_use_glm_loop_region_entry(
    hidden: torch.Tensor,
    residual: Optional[torch.Tensor],
    cycle_input: Optional[torch.Tensor],
    beta_in: Optional[torch.Tensor],
    gate_w: Optional[torch.Tensor],
    gate_b: Optional[torch.Tensor],
) -> bool:
    """Whether the inputs qualify for the fused CUDA region-entry kernel."""
    if (
        not hidden.is_cuda
        or not is_cuda_sm_at_least(9, hidden.device)
        or hidden.dtype != torch.bfloat16
        or hidden.ndim != 2
        or hidden.shape[0] == 0
        or hidden.shape[1] % 8 != 0
        or hidden.stride(1) != 1
        or hidden.data_ptr() % 16 != 0
        or (hidden.stride(0) * 2) % 16 != 0
    ):
        return False
    m, d = hidden.shape
    dev = hidden.device
    for t in (residual, cycle_input):
        if t is not None:
            if (
                not t.is_cuda
                or t.device != dev
                or t.dtype != torch.bfloat16
                or t.shape != (m, d)
                or t.stride(1) != 1
                or t.data_ptr() % 16 != 0
                or (t.stride(0) * 2) % 16 != 0
            ):
                return False
    if beta_in is not None:
        if (
            not beta_in.is_cuda
            or beta_in.device != dev
            or beta_in.dtype != torch.bfloat16
            or beta_in.shape != (m, 1)
            or beta_in.stride(1) != 1
        ):
            return False
    if gate_w is not None:
        if (
            not gate_w.is_cuda
            or gate_w.device != dev
            or gate_w.dtype != torch.bfloat16
            or gate_w.shape != (1, d)
            or not gate_w.is_contiguous()
            or gate_w.data_ptr() % 16 != 0
        ):
            return False
    if gate_b is not None:
        if (
            not gate_b.is_cuda
            or gate_b.device != dev
            or gate_b.dtype != torch.bfloat16
            or gate_b.shape != (1,)
        ):
            return False
    return True


def glm_loop_region_entry(
    hidden: torch.Tensor,
    *,
    residual: Optional[torch.Tensor] = None,
    cycle_input: Optional[torch.Tensor] = None,
    beta_in: Optional[torch.Tensor] = None,
    gate_w: Optional[torch.Tensor] = None,
    gate_b: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run fold + optional cycle blend + optional damp gate in one CUDA launch.

    Returns ``(next_hidden, cycle_input_out, beta_out)``. When ``gate_w is None``,
    ``cycle_input_out`` and ``beta_out`` are ``None``.
    """
    has_residual = residual is not None
    do_blend = cycle_input is not None
    do_gate = gate_w is not None
    next_hidden = torch.empty_like(hidden)
    cycle_input_out = torch.empty_like(hidden) if do_gate else None
    beta_out = (
        torch.empty((hidden.shape[0], 1), dtype=hidden.dtype, device=hidden.device)
        if do_gate
        else None
    )
    _jit_region_entry_module(has_residual, do_blend, do_gate).run(
        hidden,
        residual,
        cycle_input,
        beta_in,
        gate_w,
        gate_b,
        next_hidden,
        cycle_input_out,
        beta_out,
    )
    return next_hidden, cycle_input_out, beta_out
