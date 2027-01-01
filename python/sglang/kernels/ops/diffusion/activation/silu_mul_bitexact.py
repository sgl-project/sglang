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

# Plain Ascend NPU storage formats safe for raw Triton pointer access (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_NPU_VECTORCORE_CACHE: dict[int, int] = {}


def _is_plain_npu_nd(*tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return False
    try:
        import torch_npu
    except ImportError:
        return False
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if get_fmt is None:
        return False
    for t in tensors:
        if t.layout != torch.strided or t.is_meta:
            return False
        if get_fmt(t) not in _PLAIN_NPU_FORMATS:
            return False
    return True


def can_use_silu_mul_bitexact_npu(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether Ascend NPU tensors satisfy all preconditions of ``fused_silu_mul_bitexact``."""
    return (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and a.dtype is torch.bfloat16
        and b.dtype is torch.bfloat16
        and a.device.type == "npu"
        and b.device == a.device
        and a.shape == b.shape
        and a.is_contiguous()
        and b.is_contiguous()
        and a.numel() > 0
        and _is_plain_npu_nd(a, b)
    )


def can_use_packed_silu_mul_bitexact_npu(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> bool:
    """Whether Ascend NPU tensors satisfy all preconditions of ``fused_packed_silu_mul_bitexact``."""
    if not (
        not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.dtype is torch.bfloat16
        and x.dim() == 3
        and x.stride(-1) == 1
        and x.stride(-2) >= x.shape[-1]
        and x.stride(0) == x.shape[1] * x.stride(1)
        and x.shape[-1] % 2 == 0
        and x.numel() > 0
        and _is_plain_npu_nd(x)
    ):
        return False
    if out is None:
        return True
    hidden = x.shape[-1] // 2
    return (
        isinstance(out, torch.Tensor)
        and out.shape == (*x.shape[:-1], hidden)
        and out.dtype is x.dtype
        and out.device == x.device
        and out.stride(-1) == 1
        and out.stride(-2) >= hidden
        and out.stride(0) == out.shape[1] * out.stride(1)
        and _is_plain_npu_nd(out)
        and out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    )


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40


@triton.jit
def _silu_mul_kernel(
    out_ptr,
    a_ptr,
    b_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = round_bf16_to_fp32(a * tl.sigmoid(a))
    tl.store(out_ptr + offs, s * b, mask=mask)  # store rounds the multiply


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


@triton.jit(do_not_specialize=["numel", "num_programs"])
def _silu_mul_npu_kernel(
    out_ptr,
    a_ptr,
    b_ptr,
    numel,
    num_programs,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n64 = numel.to(tl.int64)
    total_blocks = tl.cdiv(n64, BLOCK)
    blk = pid
    while blk < total_blocks:
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n64
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = (a * tl.sigmoid(a)).to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + offs, (s * b).to(tl.bfloat16), mask=mask)
        blk += num_programs


@triton.jit(
    do_not_specialize=["num_rows", "row_stride", "out_row_stride", "num_programs"]
)
def _packed_silu_mul_npu_kernel(
    out_ptr,
    x_ptr,
    num_rows,
    row_stride,
    out_row_stride,
    num_programs,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows64 = num_rows.to(tl.int64)
    row_stride64 = row_stride.to(tl.int64)
    out_row_stride64 = out_row_stride.to(tl.int64)
    bpr = tl.cdiv(D, BLOCK)
    total_blocks = rows64 * bpr
    c_offs = tl.arange(0, BLOCK)
    idx = pid
    while idx < total_blocks:
        row = idx // bpr
        col_start = (idx % bpr) * BLOCK
        mask = (col_start + c_offs) < D
        x_tile_ptr = x_ptr + row * row_stride64 + col_start
        out_tile_ptr = out_ptr + row * out_row_stride64 + col_start
        a = tl.load(x_tile_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x_tile_ptr + D + c_offs, mask=mask, other=0.0).to(tl.float32)
        s = (a * tl.sigmoid(a)).to(tl.bfloat16).to(tl.float32)
        tl.store(out_tile_ptr + c_offs, (s * b).to(tl.bfloat16), mask=mask)
        idx += num_programs


def _fake_silu_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(a)


@replay_launches
def _fused_silu_mul_bitexact_cuda(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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
            numel,
            BLOCK=1024,
        )
    return out


def _fused_silu_mul_bitexact_npu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not can_use_silu_mul_bitexact_npu(a, b):
        raise RuntimeError("invalid input for fused_silu_mul_bitexact")
    out = torch.empty_like(a)
    numel = a.numel()
    block = 4096
    dev_idx = (
        a.device.index if a.device.index is not None else torch.npu.current_device()
    )
    num_programs = min(
        _npu_num_vectorcore(dev_idx) * 4, triton.cdiv(numel, block), 65535
    )
    with torch.npu.device(dev_idx):
        _silu_mul_npu_kernel[(num_programs,)](
            out,
            a,
            b,
            numel,
            num_programs,
            BLOCK=block,
        )
    return out


@register_custom_op(
    op_name="triton_fused_silu_mul_bitexact",
    mutates_args=[],
    fake_impl=_fake_silu_mul,
)
def fused_silu_mul_bitexact(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``silu(a) * b``, bit-exact vs the eager two-kernel chain."""
    if a.device.type == "npu":
        return _fused_silu_mul_bitexact_npu(a, b)
    return _fused_silu_mul_bitexact_cuda(a, b)


@replay_launches
def _fused_packed_silu_mul_bitexact_cuda(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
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


def _fused_packed_silu_mul_bitexact_npu(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    if not can_use_packed_silu_mul_bitexact_npu(x, out):
        raise RuntimeError("unsupported input or output for packed fused SiLU-mul")
    hidden = x.shape[-1] // 2
    rows = x.numel() // x.shape[-1]
    row_stride = x.stride(-2)
    if out is None:
        out = torch.empty((*x.shape[:-1], hidden), dtype=x.dtype, device=x.device)
    block = min(4096, max(16, triton.next_power_of_2(hidden)))
    total_blocks = rows * triton.cdiv(hidden, block)
    dev_idx = (
        x.device.index if x.device.index is not None else torch.npu.current_device()
    )
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_blocks, 65535)
    with torch.npu.device(dev_idx):
        _packed_silu_mul_npu_kernel[(num_programs,)](
            out,
            x,
            rows,
            row_stride,
            out.stride(-2),
            num_programs,
            D=hidden,
            BLOCK=block,
        )
    return out


def fused_packed_silu_mul_bitexact(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Bit-exact SwiGLU over a contiguous packed ``[..., 2 * D]`` input.

    ``out`` may be a column slice of a wider buffer (row-strided ``[..., D]``),
    so the result can land directly inside the next GEMM's input.
    """
    if x.device.type == "npu":
        return _fused_packed_silu_mul_bitexact_npu(x, out)
    return _fused_packed_silu_mul_bitexact_cuda(x, out)
