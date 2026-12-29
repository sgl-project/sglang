"""One-launch GLM LoopLM region entry (glm_loop.GlmLoopDecoderLayer._enter_region).

Per token row, in the eager order and bf16 roundings of

    h     = x + beta * (z - x)                      # blend_cycle_output (optional)
    beta' = sigmoid(gate(rms_norm(h, eps=None)))    # damp_beta (optional)
    copy  = h.clone()                               # (optional)

which the eager path runs as up to eight launches (sub, mul, add, rms_norm, bias
copy, hipBLASLt GEMV, sigmoid, clone). The blend and the clone are bit-identical;
rms_norm and the 1-output gate differ only in fp32 summation order.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _region_entry_kernel(
    z_ptr,
    x_ptr,
    beta_ptr,
    w_ptr,
    b_ptr,
    h_ptr,
    copy_ptr,
    beta_out_ptr,
    z_stride,
    x_stride,
    h_stride,
    copy_stride,
    H,
    eps,
    BLEND: tl.constexpr,
    GATE: tl.constexpr,
    COPY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    z = tl.load(z_ptr + row * z_stride + offs, mask=mask, other=0.0)
    if BLEND:
        x = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0)
        beta = tl.load(beta_ptr + row).to(tl.float32)
        d = (z.to(tl.float32) - x.to(tl.float32)).to(tl.bfloat16)
        m = (beta * d.to(tl.float32)).to(tl.bfloat16)
        h = (x.to(tl.float32) + m.to(tl.float32)).to(tl.bfloat16)
        tl.store(h_ptr + row * h_stride + offs, h, mask=mask)
    else:
        h = z
    if COPY:
        tl.store(copy_ptr + row * copy_stride + offs, h, mask=mask)
    if GATE:
        hf = h.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(hf * hf, axis=0) / H + eps)
        n = (hf * rstd).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.sum(n * w, axis=0) + tl.load(b_ptr).to(tl.float32)
        v = v.to(tl.bfloat16).to(tl.float32)
        tl.store(beta_out_ptr + row, tl.sigmoid(v).to(tl.bfloat16))


def glm_loop_region_entry(
    cycle_output: torch.Tensor,
    cycle_input: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    gate: Optional[torch.nn.Linear],
    copy: bool,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
    """(h, beta' [M, 1] or None, h copy or None), or None when not covered
    (non-bf16, non-2D, unit-stride rows, empty batch, or a non-bf16 gate)."""
    z = cycle_output
    blend = cycle_input is not None
    if z.dim() != 2 or z.dtype != torch.bfloat16 or z.stride(1) != 1 or z.shape[0] == 0:
        return None
    m, hidden = z.shape
    if blend and (
        beta is None
        or cycle_input.shape != z.shape
        or cycle_input.dtype != torch.bfloat16
        or cycle_input.stride(1) != 1
        or beta.dtype != torch.bfloat16
        or beta.numel() != m
        or not beta.is_contiguous()
    ):
        return None
    if gate is not None and (
        gate.weight.dtype != torch.bfloat16
        or tuple(gate.weight.shape) != (1, hidden)
        or not gate.weight.is_contiguous()
        or gate.bias is None
        or gate.bias.dtype != torch.bfloat16
    ):
        return None
    h = torch.empty_like(z) if blend else z
    out_copy = torch.empty_like(z) if copy else None
    beta_out = (
        torch.empty((m, 1), dtype=torch.bfloat16, device=z.device)
        if gate is not None
        else None
    )
    _region_entry_kernel[(m,)](
        z,
        cycle_input if blend else z,
        beta if blend else z,
        gate.weight if gate is not None else z,
        gate.bias if gate is not None else z,
        h,
        out_copy if copy else z,
        beta_out if gate is not None else z,
        z.stride(0),
        cycle_input.stride(0) if blend else 0,
        h.stride(0),
        out_copy.stride(0) if copy else 0,
        hidden,
        # torch.nn.functional.rms_norm(eps=None) uses the fp32 opmath epsilon.
        torch.finfo(torch.float32).eps,
        BLEND=blend,
        GATE=gate is not None,
        COPY=copy,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return h, beta_out, out_copy
