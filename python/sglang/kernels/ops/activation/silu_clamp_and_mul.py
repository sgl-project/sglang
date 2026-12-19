# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


@triton.jit
def _silu_clamp_and_mul_kernel(
    x_ptr,
    out_ptr,
    x_stride_row,
    out_stride_row,
    d,
    limit,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    offs = tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < d
    row_base = x_ptr + row * x_stride_row
    gate = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(row_base + d + offs, mask=mask, other=0.0).to(tl.float32)
    silu_g = tl.minimum(gate * tl.sigmoid(gate), limit)
    clamped_u = tl.maximum(tl.minimum(up, limit), -limit)
    res = (silu_g * clamped_u).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * out_stride_row + offs, res, mask=mask)


def silu_clamp_and_mul(
    x: torch.Tensor, limit: float, out: torch.Tensor | None = None
) -> torch.Tensor:
    assert x.ndim == 2 and x.shape[1] % 2 == 0
    rows, two_d = x.shape
    d = two_d // 2
    out = (
        out.reshape(rows, d)
        if out is not None
        else torch.empty((rows, d), dtype=x.dtype, device=x.device)
    )
    if rows == 0:
        return out
    block_d = min(1024, triton.next_power_of_2(d))
    grid = (rows, triton.cdiv(d, block_d))
    _silu_clamp_and_mul_kernel[grid](
        x,
        out,
        x.stride(0),
        out.stride(0),
        d,
        float(limit),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


@triton.jit
def _head_sigmoid_gate_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    x_stride_row,
    gate_stride_row,
    out_stride_row,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    g = tl.load(gate_ptr + row * gate_stride_row + head).to(tl.float32)
    scale = tl.sigmoid(g)
    x = tl.load(x_ptr + row * x_stride_row + head * D + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    out = (x * scale).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * out_stride_row + head * D + offs, out, mask=mask)


@triton.jit
def _head_sigmoid_gate_row_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    x_stride_row,
    gate_stride_row,
    out_stride_row,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_D)
    h_mask = h < HEADS
    d_mask = d < D
    mask = h_mask[:, None] & d_mask[None, :]
    g = tl.load(gate_ptr + row * gate_stride_row + h, mask=h_mask, other=0.0).to(
        tl.float32
    )
    scale = tl.sigmoid(g)
    offs = h[:, None] * D + d[None, :]
    x = tl.load(x_ptr + row * x_stride_row + offs, mask=mask, other=0.0).to(tl.float32)
    out = (x * scale[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * out_stride_row + offs, out, mask=mask)


def apply_head_sigmoid_gate(
    x: torch.Tensor, gate: torch.Tensor, *, num_heads: int, head_dim: int
) -> torch.Tensor:
    rows = x.shape[0]
    x_2d = x.reshape(rows, num_heads * head_dim)
    out = torch.empty_like(x_2d)
    if rows == 0:
        return out
    block_d = triton.next_power_of_2(head_dim)
    if rows >= 512 and num_heads <= 16:
        block_h = triton.next_power_of_2(num_heads)
        _head_sigmoid_gate_row_kernel[(rows,)](
            x_2d,
            gate,
            out,
            x_2d.stride(0),
            gate.stride(0),
            out.stride(0),
            HEADS=num_heads,
            D=head_dim,
            BLOCK_H=block_h,
            BLOCK_D=block_d,
            num_warps=4,
        )
    else:
        _head_sigmoid_gate_kernel[(rows, num_heads)](
            x_2d,
            gate,
            out,
            x_2d.stride(0),
            gate.stride(0),
            out.stride(0),
            HEADS=num_heads,
            D=head_dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return out
