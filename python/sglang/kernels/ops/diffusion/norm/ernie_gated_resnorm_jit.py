# SPDX-License-Identifier: Apache-2.0
"""Register-cached bit-exact CUDA JIT kernel for ERNIE-Image RMSNorm + adaLN."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import load_jit, make_cpp_args

_SUPPORTED_DIMS = {4096: 64, 2048: 32}
_READY_DIMS: set[int] = set()


@lru_cache(maxsize=4)
def _load_ernie_gated_resnorm_module(hidden_dim: int):
    tpr = _SUPPORTED_DIMS[hidden_dim]
    args = make_cpp_args(hidden_dim, tpr)
    mod = load_jit(
        "ernie_gated_resnorm",
        *args,
        cuda_files=["diffusion/ernie_gated_resnorm.cuh"],
        cuda_wrappers=[
            ("run_gated", f"sglang::ernie_gated_resnorm::Kernel<{args}>::run_gated"),
            ("run_norm", f"sglang::ernie_gated_resnorm::Kernel<{args}>::run_norm"),
        ],
    )
    _READY_DIMS.add(hidden_dim)
    return mod


def warmup_ernie_gated_resnorm(hidden_dim: int = 4096) -> None:
    if hidden_dim not in _SUPPORTED_DIMS or not torch.cuda.is_available():
        return
    if torch.version.hip is not None or not current_arch().is_sm_at_least(9):
        return
    if torch.cuda.is_current_stream_capturing():
        return
    _load_ernie_gated_resnorm_module(hidden_dim)


def can_use_ernie_gated_resnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> bool:
    if (
        torch.version.hip is not None
        or not x.is_cuda
        or x.dtype is not torch.bfloat16
        or x.ndim != 3
        or not x.is_contiguous()
    ):
        return False
    b, _, d = x.shape
    if d not in _SUPPORTED_DIMS:
        return False
    if not current_arch().is_sm_at_least(9):
        return False
    if torch.cuda.is_current_stream_capturing() and d not in _READY_DIMS:
        return False
    dev = x.device
    if (
        weight.dtype is not torch.bfloat16
        or weight.device != dev
        or weight.shape != (d,)
        or not weight.is_contiguous()
    ):
        return False
    mod_shape = (b, 1, d)
    for t in (scale, shift):
        if (
            t.dtype is not torch.bfloat16
            or t.device != dev
            or t.shape != mod_shape
            or not t.is_contiguous()
        ):
            return False
    if residual is not None:
        if (
            gate is None
            or residual.dtype is not torch.bfloat16
            or residual.device != dev
            or residual.shape != x.shape
            or not residual.is_contiguous()
            or gate.dtype is not torch.bfloat16
            or gate.device != dev
            or gate.shape != mod_shape
            or not gate.is_contiguous()
        ):
            return False
    return True


def ernie_gated_resnorm_raw(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, s, d = residual.shape
    mod = _load_ernie_gated_resnorm_module(d)
    res_out = torch.empty_like(residual)
    out = torch.empty_like(residual)
    mod.run_gated(
        residual.view(b * s, d),
        update.view(b * s, d),
        gate.view(b, d),
        weight,
        scale.view(b, d),
        shift.view(b, d),
        res_out.view(b * s, d),
        out.view(b * s, d),
        s,
        float(eps),
    )
    return out, res_out


def ernie_norm_modulate_raw(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    b, s, d = x.shape
    mod = _load_ernie_gated_resnorm_module(d)
    out = torch.empty_like(x)
    mod.run_norm(
        x.view(b * s, d),
        weight,
        scale.view(b, d),
        shift.view(b, d),
        out.view(b * s, d),
        s,
        float(eps),
    )
    return out
