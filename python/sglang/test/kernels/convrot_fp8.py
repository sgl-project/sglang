"""Test introspection of the convrot_fp8 rotate prologues.

Which rotate kernel ``sglang.kernels.ops.gemm.convrot_fp8`` picks for given
operands, and the two row-prologue ops with the BF16 tensor their prologue
rotates stored beside the codes (the codes hide most one-ulp differences of
it). A JIT module of its own, built from the rotate module's sources and flags.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.gemm.convrot_fp8 import (
    E4M3,
    PROLOGUE_RMSNORM_SCALE,
    _convrot_fp8_cuda_flags,
    _require_supported_capability,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ENTRIES = (
    "convrot_fp8_gated_rotate_kernel_id",
    "convrot_fp8_layernorm_scale_probe",
    "convrot_fp8_layernorm_scale_rotate_kernel_id",
    "convrot_fp8_rmsnorm_scale_probe",
    "convrot_fp8_rmsnorm_scale_rotate_kernel_id",
)


@cache_once
def _jit_convrot_fp8_probe_module() -> Module:
    _require_supported_capability("convrot_fp8_probe")
    return load_jit(
        "convrot_fp8_probe",
        cuda_files=["gemm/convrot_fp8/convrot_fp8_probe.cuh"],
        cuda_wrappers=[(name, name) for name in _ENTRIES],
        extra_dependencies=["cutlass"],
        extra_cuda_cflags=_convrot_fp8_cuda_flags(),
    )


def convrot_fp8_gated_rotate_kernel_id(
    gate: torch.Tensor,
    up: torch.Tensor,
    group_size: int,
    *,
    prologue: int,
    fused_weight_q: torch.Tensor | None = None,
) -> int:
    """Which rotate kernel ``convrot_fp8_rotate_quantize_gated`` launches, or
    with ``fused_weight_q`` ``convrot_fp8_fused_linear_gated`` on that weight:
    0 the register-resident kernel, another id a kernel routed on CC 10.3."""
    return _jit_convrot_fp8_probe_module().convrot_fp8_gated_rotate_kernel_id(
        gate, up, group_size, prologue, fused_weight_q
    )


def convrot_fp8_layernorm_scale_probe(
    x: torch.Tensor, scale: torch.Tensor, eps: float, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(normed, x_q, x_scale) of ``convrot_fp8_rotate_quantize_layernorm_scale``,
    ``normed`` being the BF16 [M, K] tensor its prologue rotates."""
    normed = torch.empty_like(x)
    x_q = torch.empty(x.shape, dtype=E4M3, device=x.device)
    x_scale = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    _jit_convrot_fp8_probe_module().convrot_fp8_layernorm_scale_probe(
        normed, x_q, x_scale, x, scale, eps, group_size
    )
    return normed, x_q, x_scale


def convrot_fp8_layernorm_scale_rotate_kernel_id(
    x: torch.Tensor, scale: torch.Tensor, group_size: int
) -> int:
    """Which kernel ``convrot_fp8_rotate_quantize_layernorm_scale`` launches for
    these operands: 17, or 0 when it has none (the op then raises)."""
    return _jit_convrot_fp8_probe_module().convrot_fp8_layernorm_scale_rotate_kernel_id(
        x, scale, group_size
    )


def convrot_fp8_rmsnorm_scale_probe(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    group_size: int,
    prologue: int = PROLOGUE_RMSNORM_SCALE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(normed, x_q, x_scale) of ``convrot_fp8_rotate_quantize_rmsnorm_scale``,
    ``normed`` being the BF16 [M, K] tensor its prologue rotates."""
    normed = torch.empty_like(x)
    x_q = torch.empty(x.shape, dtype=E4M3, device=x.device)
    x_scale = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    _jit_convrot_fp8_probe_module().convrot_fp8_rmsnorm_scale_probe(
        normed, x_q, x_scale, x, weight, scale, eps, group_size, prologue
    )
    return normed, x_q, x_scale


def convrot_fp8_rmsnorm_scale_rotate_kernel_id(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    prologue: int = PROLOGUE_RMSNORM_SCALE,
) -> int:
    """Which kernel ``convrot_fp8_rotate_quantize_rmsnorm_scale`` launches for
    these operands: 18 (19 with ``PROLOGUE_RMSNORM_ONE_PLUS_SCALE``), or 0 when
    it has none (the op then raises)."""
    return _jit_convrot_fp8_probe_module().convrot_fp8_rmsnorm_scale_rotate_kernel_id(
        x, weight, scale, group_size, prologue
    )
