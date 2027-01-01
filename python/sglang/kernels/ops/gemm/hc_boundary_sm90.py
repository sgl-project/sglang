# SPDX-License-Identifier: Apache-2.0
"""SM90 deterministic fused gated hyper-connection boundary (M=1..16) and
prefill combine+RMSNorm (M>16)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_STREAMS = 4
_HIDDEN = 2048
_WIDTH = _STREAMS * _HIDDEN
_RANK = 256
_MAX_ROWS = 16
_ALIGNMENT = 16


@cache_once
def _module() -> Module:
    return load_jit(
        "hc_boundary_sm90",
        cuda_files=["gemm/hc_boundary_sm90.cuh"],
        cuda_wrappers=[
            ("hc_boundary", "sglang::hc_boundary_sm90::hc_boundary"),
            ("hc_boundary_apply", "sglang::hc_boundary_sm90::hc_boundary_apply"),
            ("hc_combine_norm", "sglang::hc_boundary_sm90::hc_combine_norm"),
            ("hc_norm_mix", "sglang::hc_boundary_sm90::hc_norm_mix"),
            ("hc_mix", "sglang::hc_boundary_sm90::hc_mix"),
        ],
    )


def _aligned_bf16(tensor: torch.Tensor, shape: tuple[int, ...]) -> bool:
    return (
        tensor.shape == shape
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
        and not tensor.is_neg()
        and tensor.data_ptr() % _ALIGNMENT == 0
    )


def can_use_hc_boundary_sm90(
    hyper_input: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    norm_weight: torch.Tensor | None = None,
) -> bool:
    """Return whether the SM90 fused HC boundary kernels support these operands."""
    if not (
        hyper_input.is_cuda
        and current_arch().is_sm(9, 0)
        and not torch.compiler.is_compiling()
        and hc_count == _STREAMS
        and hidden_size == _HIDDEN
        and hyper_input.ndim == 2
        and 1 <= hyper_input.shape[0] <= _MAX_ROWS
    ):
        return False
    rows = hyper_input.shape[0]
    if not (
        hyper_input.device == down.device == up.device
        and _aligned_bf16(hyper_input, (rows, _WIDTH))
        and _aligned_bf16(down, (_RANK, _WIDTH))
        and _aligned_bf16(up, (_WIDTH, _RANK))
    ):
        return False
    return norm_weight is None or (
        norm_weight.device == hyper_input.device
        and _aligned_bf16(norm_weight, (_WIDTH,))
    )


def can_use_hc_combine_norm_sm90(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> bool:
    """Return whether SM90 fused combine + next RMSNorm supports these operands (M > 16)."""
    if not (
        residual.is_cuda
        and current_arch().is_sm(9, 0)
        and not torch.compiler.is_compiling()
        and hc_count == _STREAMS
        and hidden_size == _HIDDEN
        and residual.ndim == 2
        and residual.shape[0] > _MAX_ROWS
    ):
        return False
    rows = residual.shape[0]
    return (
        residual.device
        == block_output.device
        == normed_residual.device
        == inject_weight.device
        == norm_weight.device
        and _aligned_bf16(residual, (rows, _WIDTH))
        and _aligned_bf16(normed_residual, (rows, _WIDTH))
        and _aligned_bf16(inject_weight, (_STREAMS, _WIDTH))
        and _aligned_bf16(norm_weight, (_WIDTH,))
        and block_output.shape == (rows, _HIDDEN)
        and block_output.dtype == torch.bfloat16
        and not block_output.is_neg()
    )


def hc_boundary_sm90(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    inject: torch.Tensor | None,
    eps: float,
    combine: tuple[torch.Tensor, torch.Tensor] | None = None,
    x_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return (mixed [M, 2048], hyper_input [M, 8192], normed, gate [M, 4] fp32).

    With ``combine = (block_output, gate_prev)``, ``x`` is the previous
    residual and the combined hyper input is written to ``x_out``.
    """
    rows = x.shape[0]
    normed = torch.empty_like(x)
    mixed = x.new_empty((rows, _HIDDEN))
    t = x.new_empty((rows, _RANK))
    gate = (
        torch.empty((rows, _STREAMS), dtype=torch.float32, device=x.device)
        if inject is not None
        else None
    )
    copy_back = None
    if combine is not None:
        y, gate_in = combine
        if x_out is None:
            x_out = torch.empty_like(x)
        elif x_out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
            # Every block reads all of x; writing the combine in place would let a
            # late block apply the residual update twice.
            copy_back, x_out = x_out, torch.empty_like(x)
    else:
        y, gate_in, x_out = x, x, x
    _module().hc_boundary(
        x,
        y,
        gate_in,
        x_out,
        norm_weight,
        down,
        up,
        inject if inject is not None else down,
        normed,
        t,
        gate if gate is not None else normed,
        mixed,
        float(eps),
        int(combine is not None),
        int(inject is not None),
    )
    if copy_back is not None:
        x_out = copy_back.copy_(x_out)
    return mixed, x_out, normed, gate


def hc_boundary_apply_sm90(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply deferred combine: bf16(R + 2 * sigmoid(gate / 4) * y)."""
    if out is None:
        out = torch.empty_like(residual)
    _module().hc_boundary_apply(block_output, residual, gate, out)
    return out


def hc_combine_norm_sm90(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel SM90 gate-dot + combine + next Gemma RMSNorm."""
    if not block_output.is_contiguous() or block_output.data_ptr() % _ALIGNMENT != 0:
        block_output = block_output.contiguous()
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    _module().hc_combine_norm(
        residual,
        block_output,
        normed_residual,
        inject_weight,
        combined,
        norm_weight,
        normalized,
        float(eps),
    )
    return combined, normalized


def hc_norm_mix_sm90(
    hyper_input: torch.Tensor,
    norm_weight: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mixed [rows, 2048], normed [rows, 8192]) as BF16 tensors."""
    rows = hyper_input.shape[0]
    normed = torch.empty_like(hyper_input)
    mixed = hyper_input.new_empty((rows, _HIDDEN))
    t = hyper_input.new_empty((rows, _RANK))
    _module().hc_norm_mix(
        hyper_input,
        norm_weight,
        down,
        up,
        normed,
        t,
        mixed,
        float(eps),
    )
    return mixed, normed


def hc_mix_sm90(
    hyper_input_normed: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    """Mix an already normalized [rows, 8192] BF16 HC stream into [rows, 2048]."""
    rows = hyper_input_normed.shape[0]
    mixed = hyper_input_normed.new_empty((rows, _HIDDEN))
    t = hyper_input_normed.new_empty((rows, _RANK))
    _module().hc_mix(hyper_input_normed, down, up, t, mixed)
    return mixed
