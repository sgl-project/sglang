# SPDX-License-Identifier: Apache-2.0
"""SM120 fused gated hyper-connection layer boundary (M = 1..16 rows)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_STREAMS = 4
_HIDDEN = 2048
_WIDTH = _STREAMS * _HIDDEN
_RANK = 256
_MAX_ROWS = 16


@cache_once
def _module() -> Module:
    return load_jit(
        "hc_boundary_sm120",
        cuda_files=["gemm/hc_boundary_sm120.cuh"],
        cuda_wrappers=[
            ("hc_boundary", "sglang::hc_boundary_sm120::hc_boundary"),
            ("hc_boundary_apply", "sglang::hc_boundary_sm120::hc_boundary_apply"),
        ],
    )


def hc_boundary_sm120(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    inject: Optional[torch.Tensor],
    eps: float,
    combine: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    x_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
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


def hc_boundary_apply_sm120(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(residual)
    _module().hc_boundary_apply(block_output, residual, gate, out)
    return out
