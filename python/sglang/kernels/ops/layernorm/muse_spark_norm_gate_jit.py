"""Fused per-head RMS norm + sigmoid gate (MuseSpark v1.2 attention output)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@cache_once
def precompile_rms_norm_gate(
    dtype: torch.dtype,
    head_dim: int,
    num_heads: int,
    has_norm: bool,
    has_weight: bool,
    has_gate: bool,
    single_group: bool,
) -> Module:
    """One module per layer shape and flags; it holds every (vector width, block)
    variant the kernel may pick per call, so no token count compiles at runtime."""
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"muse_spark_norm_gate: unsupported dtype={dtype}, expected one of {_SUPPORTED_DTYPES}"
        )
    if head_dim <= 0 or num_heads <= 0:
        raise ValueError(
            f"muse_spark_norm_gate: head_dim ({head_dim}) and num_heads ({num_heads}) must be positive"
        )
    args = make_cpp_args(
        dtype,
        head_dim,
        num_heads,
        has_norm,
        has_weight,
        has_gate,
        single_group,
        is_arch_support_pdl(),
    )
    return load_jit(
        "muse_spark_norm_gate",
        *args,
        cuda_files=["muse_spark/norm_gate.cuh"],
        cuda_wrappers=[("rms_norm_gate", f"NormGateKernel<{args}>::run")],
    )


def _grouped_gate_view(gate: torch.Tensor) -> torch.Tensor:
    """Zero-copy ``[tokens, groups, group_width]`` view of a flat or grouped gate;
    the launcher checks its sizes and strides."""
    if gate.ndim == 2:
        return gate.unsqueeze(1)
    if gate.ndim == 3:
        return gate
    raise ValueError(f"gate must be 2D or 3D, got {gate.ndim}D")


def rms_norm_gate(
    x: torch.Tensor,
    gate: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    *,
    head_dim: int,
    eps: float = 0.0,
    has_norm: bool = True,
    out: torch.Tensor | None = None,
    gate_ready: bool = False,
) -> torch.Tensor:
    """``rms_norm(x) * weight * sigmoid(gate)``, per head, with all parts optional.

    :param x: ``[num_tokens, num_heads * head_dim]``, contiguous.
    :param gate: flat ``[num_tokens, num_heads * head_dim]`` or grouped
                 ``[num_tokens, groups, heads_per_group * head_dim]``; only the
                 innermost dimension must be contiguous.
    :param weight: ``[head_dim]`` effective weight (zero-centered gamma resolved
                   by the caller), same dtype as ``x``. Ignored when
                   ``has_norm`` is False.
    :param gate_ready: when True under PDL, single-token CTAs load ``gate``
                       before ``PDLWaitPrimary``; valid only when ``gate``'s
                       producer is >=2 kernels back.
    """
    if head_dim <= 0 or x.ndim < 1 or x.shape[-1] % head_dim != 0:
        raise ValueError(
            f"muse_spark_norm_gate: last dim of x ({x.shape}) must be a multiple of positive head_dim={head_dim}"
        )
    num_heads = x.shape[-1] // head_dim

    if out is None:
        out = torch.empty_like(x)
    x_rows = x.view(-1, head_dim)
    out_rows = out.view(-1, head_dim)

    single_group = True
    if gate is not None:
        gate = _grouped_gate_view(gate)
        single_group = gate.shape[1] == 1
    if not has_norm:
        weight = None

    module = precompile_rms_norm_gate(
        x.dtype,
        head_dim,
        num_heads,
        has_norm,
        weight is not None,
        gate is not None,
        single_group,
    )
    module.rms_norm_gate(x_rows, gate, weight, out_rows, eps, gate_ready)
    return out
