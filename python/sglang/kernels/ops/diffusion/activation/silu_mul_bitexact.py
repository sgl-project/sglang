# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused ``silu(a) * b`` over two same-shape tensors.

For SwiGLU MLPs whose gate/up projections are separate GEMMs (so the
concatenated-input ``silu_and_mul`` kernels don't apply without an extra
full-width ``cat`` pass), this fuses the eager pair

    ``s = F.silu(a)`` (one kernel) ``out = s * b`` (another kernel)

into one pass while reproducing both aten bf16 rounding boundaries:
``silu`` is a single aten op (fp32 opmath, one round), the multiply rounds
once more.  ``tl.sigmoid`` lowers to the same fp32 sigmoid aten uses, which
makes the replication exact (verified ``torch.equal`` on 1M random bf16
values); callers still verify the first call and fall back on mismatch.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _silu_mul_kernel(
    out_ptr,
    a_ptr,
    b_ptr,
    amax_i32_ptr,
    numel,
    BLOCK: tl.constexpr,
    COMPUTE_ABSMAX: tl.constexpr = False,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = round_bf16_to_fp32(a * tl.sigmoid(a))
    out = (s * b).to(tl.bfloat16)
    tl.store(out_ptr + offs, out, mask=mask)
    if COMPUTE_ABSMAX:
        blk_max = tl.max(tl.abs(out.to(tl.float32)), axis=0)
        # Non-negative IEEE-754 float32 values preserve order under signed int32 max.
        tl.atomic_max(amax_i32_ptr, blk_max.to(tl.int32, bitcast=True))


@triton.jit
def _packed_silu_mul_kernel(
    out_ptr,
    x_ptr,
    num_rows,
    row_stride,
    out_row_stride,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    mask = (row < num_rows) & (cols < D)
    row_base = row * row_stride
    a = tl.load(x_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + row_base + D + cols, mask=mask, other=0.0).to(tl.float32)
    s = round_bf16_to_fp32(a * tl.sigmoid(a))
    tl.store(out_ptr + row * out_row_stride + cols, s * b, mask=mask)


def _fake_silu_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(a)


@register_custom_op(
    op_name="triton_fused_silu_mul_bitexact",
    mutates_args=[],
    fake_impl=_fake_silu_mul,
)
@replay_launches
def fused_silu_mul_bitexact(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``silu(a) * b``, bit-exact vs the eager two-kernel chain."""
    if not (
        a.dtype is torch.bfloat16
        and b.dtype is torch.bfloat16
        and a.is_cuda
        and b.is_cuda
        and a.device == b.device
        and a.shape == b.shape
        and a.is_contiguous()
        and b.is_contiguous()
        and a.numel() > 0
    ):
        raise RuntimeError("invalid input for fused_silu_mul_bitexact")
    out = torch.empty_like(a)
    numel = a.numel()
    device_module = torch.get_device_module(a.device.type)

    with device_module.device(a.device):
        _silu_mul_kernel[(triton.cdiv(numel, 1024),)](
            out,
            a,
            b,
            out,
            numel,
            BLOCK=1024,
            COMPUTE_ABSMAX=False,
        )
    return out


def fused_silu_mul_with_absmax(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact ``out = silu(a) * b`` plus global ``amax(|out|)`` in one pass."""
    a = a.contiguous()
    b = b.contiguous()
    out = torch.empty_like(a)
    amax_i32 = torch.zeros(1, dtype=torch.int32, device=a.device)
    numel = a.numel()
    if numel == 0:
        return out, amax_i32.view(torch.float32)
    device_module = torch.get_device_module(a.device.type)
    with device_module.device(a.device):
        _silu_mul_kernel[(triton.cdiv(numel, 2048),)](
            out,
            a,
            b,
            amax_i32,
            numel,
            BLOCK=2048,
            COMPUTE_ABSMAX=True,
            num_warps=4,
        )
    return out, amax_i32.view(torch.float32)


@replay_launches
def fused_packed_silu_mul_bitexact(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Bit-exact SwiGLU over a contiguous packed ``[..., 2 * D]`` input.

    ``out`` may be a column slice of a wider buffer (row-strided ``[..., D]``),
    so the result can land directly inside the next GEMM's input.
    """
    if not (
        (x.is_cuda or x.is_xpu)
        and x.dtype is torch.bfloat16
        and x.dim() == 3
        and x.stride(-1) == 1
        and x.stride(-2) >= x.shape[-1]
        and x.stride(0) == x.shape[1] * x.stride(1)
        and x.shape[-1] % 2 == 0
        and x.numel() > 0
    ):
        raise RuntimeError("unsupported input for packed fused SiLU-mul")
    hidden = x.shape[-1] // 2
    rows = x.numel() // x.shape[-1]
    row_stride = x.stride(-2)
    if out is None:
        out = torch.empty((*x.shape[:-1], hidden), dtype=x.dtype, device=x.device)
    elif not (
        out.shape == (*x.shape[:-1], hidden)
        and out.dtype is x.dtype
        and out.device == x.device
        and out.stride(-1) == 1
        and out.stride(0) == out.shape[1] * out.stride(1)
    ):
        raise RuntimeError("unsupported output for packed fused SiLU-mul")
    with torch.get_device_module(x.device).device(x.device):
        _packed_silu_mul_kernel[(rows, triton.cdiv(hidden, 1024))](
            out,
            x,
            rows,
            row_stride,
            out.stride(-2),
            D=hidden,
            BLOCK=1024,
        )
    return out
