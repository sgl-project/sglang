# SPDX-License-Identifier: Apache-2.0
"""Fused 2-argument ``F.silu(gate) * up`` Triton kernel.

Avoids materializing the intermediate ``F.silu(gate)`` tensor in BF16/FP16 by
keeping the SiLU result in FP32 registers before multiplying by ``up``.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.ops.diffusion.common.platform import is_cuda


@triton.jit
def _silu_mul_2arg_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def can_use_silu_mul_2arg(gate: torch.Tensor, up: torch.Tensor) -> bool:
    return (
        is_cuda()
        and gate.is_cuda
        and up.is_cuda
        and gate.device == up.device
        and gate.shape == up.shape
        and gate.dtype == up.dtype
        and gate.dtype in (torch.bfloat16, torch.float16)
        and gate.is_contiguous()
        and up.is_contiguous()
        and gate.numel() > 0
    )


def silu_mul_2arg(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(gate)
    n_elements = gate.numel()
    block = 1024
    grid = (triton.cdiv(n_elements, block),)
    _silu_mul_2arg_kernel[grid](
        gate,
        up,
        out,
        n_elements,
        BLOCK=block,
        num_warps=4,
    )
    return out
