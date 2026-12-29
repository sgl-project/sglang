"""Scale gfx950 DSA head gates and query scales in FP32."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _head_gate_scale_kernel(
    gate_ptr,
    q_scale_ptr,
    out_ptr,
    c,
    total,
    H: tl.constexpr,
    gate_row_stride,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    row = offs // H
    col = offs % H
    g = tl.load(gate_ptr + row * gate_row_stride + col, mask=mask).to(tl.float32)
    s = tl.load(q_scale_ptr + offs, mask=mask)
    prod = g * s
    tl.store(out_ptr + offs, prod * c, mask=mask)


def dsa_head_gate_scale(
    gate: torch.Tensor, q_scale: torch.Tensor, c: float
) -> Optional[torch.Tensor]:
    """fp32 [M, H, 1] gate * q_scale * c, or None when the inputs are not the
    bf16 [M, H] gate and contiguous fp32 [M, H, 1] scale this kernel covers."""
    if (
        not gate.is_cuda
        or gate.dim() != 2
        or gate.dtype != torch.bfloat16
        or gate.stride(1) != 1
    ):
        return None
    m, h = gate.shape
    if (
        q_scale.dtype != torch.float32
        or tuple(q_scale.shape) != (m, h, 1)
        or not q_scale.is_contiguous()
        or q_scale.device != gate.device
    ):
        return None
    out = torch.empty((m, h, 1), dtype=torch.float32, device=gate.device)
    total = m * h
    if total == 0:
        return out
    block = 256
    _head_gate_scale_kernel[(triton.cdiv(total, block),)](
        gate, q_scale, out, c, total, h, gate.stride(0), BLOCK=block, num_warps=4
    )
    return out
