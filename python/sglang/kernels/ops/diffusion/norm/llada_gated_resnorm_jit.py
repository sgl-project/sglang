# SPDX-License-Identifier: Apache-2.0
"""Bit-exact register-cached CUDA JIT kernels for LLaDA-Image gated ResNorm."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    is_musa_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_DIMS = frozenset((2048, 3072, 3840, 4096))
_WARMED_KEYS: set[tuple[str, int, int, bool]] = set()


def _vec_bytes() -> int:
    if is_hip_runtime() or is_musa_runtime():
        return 16
    return 32 if current_arch().is_sm_at_least(10) else 16


@cache_once
def _jit_norm_scale_module(dim: int, vec_bytes: int) -> Module:
    args = make_cpp_args(dim, vec_bytes, is_arch_support_pdl())
    return load_jit(
        "llada_norm_scale",
        *args,
        cuda_files=["diffusion/llada_gated_resnorm.cuh"],
        cuda_wrappers=[
            (
                "norm_scale",
                f"sglang::llada_gated_resnorm::LLaDANormScaleKernel<{args}>::run",
            )
        ],
    )


@cache_once
def _jit_gated_resnorm_module(
    dim: int, vec_bytes: int, has_next: bool, apply_tanh: bool
) -> Module:
    args = make_cpp_args(dim, vec_bytes, has_next, apply_tanh, is_arch_support_pdl())
    suffix = "tanh" if apply_tanh else "pretanh"
    name = (
        f"llada_gated_resnorm_chain_{suffix}"
        if has_next
        else f"llada_gated_resnorm_final_{suffix}"
    )
    return load_jit(
        name,
        *args,
        cuda_files=["diffusion/llada_gated_resnorm.cuh"],
        cuda_wrappers=[
            (
                "gated_resnorm",
                f"sglang::llada_gated_resnorm::LLaDAGatedResNormKernel<{args}>::run",
            )
        ],
    )


def _modulation_strides(
    mod: torch.Tensor, batch_size: int, seq_len: int, dim: int
) -> tuple[int, int] | None:
    if not (mod.is_cuda and mod.dtype == torch.bfloat16 and mod.is_contiguous()):
        return None
    if mod.shape == (batch_size, 1, dim):
        return (dim, 0)
    if mod.shape == (1, 1, dim):
        return (0, 0)
    if mod.shape == (batch_size, seq_len, dim):
        return (seq_len * dim, dim)
    return None


def can_use_llada_gated_resnorm(
    x: torch.Tensor,
    w_in: torch.Tensor,
    *,
    kind: str = "chain",
    apply_tanh: bool = False,
) -> bool:
    if (
        not x.is_cuda
        or not current_arch().is_sm_at_least(8)
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or not x.is_contiguous()
        or x.shape[-1] not in _SUPPORTED_DIMS
        or w_in.dtype != torch.bfloat16
        or not w_in.is_contiguous()
        or w_in.shape != (x.shape[-1],)
    ):
        return False
    dim = int(x.shape[-1])
    vb = _vec_bytes()
    key = (kind, dim, vb, apply_tanh)
    return not (torch.cuda.is_current_stream_capturing() and key not in _WARMED_KEYS)


def _fake_norm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return torch.empty_like(x)


@register_custom_op(
    op_name="llada_norm_scale",
    mutates_args=[],
    fake_impl=_fake_norm_scale,
)
def llada_norm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    batch_size, seq_len, dim = x.shape
    strides = _modulation_strides(scale, batch_size, seq_len, dim)
    if strides is None:
        raise ValueError(
            f"Unsupported scale shape {tuple(scale.shape)} for x {tuple(x.shape)}"
        )
    vb = _vec_bytes()
    mod = _jit_norm_scale_module(dim, vb)
    _WARMED_KEYS.add(("norm_scale", dim, vb, False))
    out = torch.empty_like(x)
    mod.norm_scale(
        x.view(-1, dim),
        weight,
        scale.reshape(-1),
        out.view(-1, dim),
        seq_len,
        strides[0],
        strides[1],
        float(eps),
    )
    return out


def _fake_gated_resnorm_chain(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_in: torch.Tensor,
    gate: torch.Tensor,
    w_next: torch.Tensor,
    scale_next: torch.Tensor,
    eps: float = 1e-5,
    apply_tanh: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(residual), torch.empty_like(x)


@register_custom_op(
    op_name="llada_gated_resnorm_chain",
    mutates_args=[],
    fake_impl=_fake_gated_resnorm_chain,
)
def llada_gated_resnorm_chain(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_in: torch.Tensor,
    gate: torch.Tensor,
    w_next: torch.Tensor,
    scale_next: torch.Tensor,
    eps: float = 1e-5,
    apply_tanh: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, seq_len, dim = x.shape
    g_strides = _modulation_strides(gate, batch_size, seq_len, dim)
    s_strides = _modulation_strides(scale_next, batch_size, seq_len, dim)
    if g_strides is None or s_strides is None:
        raise ValueError("Unsupported gate/scale shape for llada_gated_resnorm_chain")
    vb = _vec_bytes()
    mod = _jit_gated_resnorm_module(dim, vb, True, apply_tanh)
    _WARMED_KEYS.add(("chain", dim, vb, apply_tanh))
    res_out = torch.empty_like(residual)
    out = torch.empty_like(x)
    mod.gated_resnorm(
        x.view(-1, dim),
        residual.view(-1, dim),
        w_in,
        gate.reshape(-1),
        w_next,
        scale_next.reshape(-1),
        res_out.view(-1, dim),
        out.view(-1, dim),
        seq_len,
        g_strides[0],
        g_strides[1],
        s_strides[0],
        s_strides[1],
        float(eps),
    )
    return res_out, out


def _fake_gated_resnorm_final(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_in: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-5,
    apply_tanh: bool = False,
) -> torch.Tensor:
    return torch.empty_like(residual)


@register_custom_op(
    op_name="llada_gated_resnorm_final",
    mutates_args=[],
    fake_impl=_fake_gated_resnorm_final,
)
def llada_gated_resnorm_final(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_in: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-5,
    apply_tanh: bool = False,
) -> torch.Tensor:
    batch_size, seq_len, dim = x.shape
    g_strides = _modulation_strides(gate, batch_size, seq_len, dim)
    if g_strides is None:
        raise ValueError("Unsupported gate shape for llada_gated_resnorm_final")
    vb = _vec_bytes()
    mod = _jit_gated_resnorm_module(dim, vb, False, apply_tanh)
    _WARMED_KEYS.add(("final", dim, vb, apply_tanh))
    res_out = torch.empty_like(residual)
    mod.gated_resnorm(
        x.view(-1, dim),
        residual.view(-1, dim),
        w_in,
        gate.reshape(-1),
        w_in,
        gate.reshape(-1),
        res_out.view(-1, dim),
        res_out.view(-1, dim),
        seq_len,
        g_strides[0],
        g_strides[1],
        0,
        0,
        float(eps),
    )
    return res_out
