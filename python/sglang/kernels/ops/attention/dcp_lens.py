"""layers.dcp.layout.get_dcp_lens in one launch (its torch form is six, twelve
with ``start``); bitwise equal for any integer lengths."""

import torch
import triton
import triton.language as tl


@triton.jit
def _floor_div_mod(x, d):
    # torch's floor division and remainder (d > 0)
    q = x // d
    r = x - q * d
    q = tl.where(r < 0, q - 1, q)
    r = tl.where(r < 0, r + d, r)
    return q, r


@triton.jit
def _count_before(end, cycle, lo, interleave):
    full, rem = _floor_div_mod(end, cycle)
    return full * interleave + tl.minimum(tl.maximum(rem - lo, 0), interleave)


@triton.jit
def _dcp_lens_kernel(
    lens_ptr,
    start_ptr,
    out_ptr,
    n,
    cycle,
    lo,
    interleave,
    HAS_START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    lens = tl.load(lens_ptr + offs, mask=mask, other=0).to(tl.int64)
    if HAS_START:
        start = tl.load(start_ptr + offs, mask=mask, other=0).to(tl.int64)
        out = _count_before(start + lens, cycle, lo, interleave) - _count_before(
            start, cycle, lo, interleave
        )
    else:
        out = _count_before(lens, cycle, lo, interleave)
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def dcp_lens_fused_ok(lens: torch.Tensor, start) -> bool:
    return (
        lens.is_cuda
        and lens.dim() == 1
        and lens.is_contiguous()
        and lens.dtype in (torch.int32, torch.int64)
        and (
            start is None
            or (
                start.is_cuda
                and start.shape == lens.shape
                and start.is_contiguous()
                and start.dtype == lens.dtype
            )
        )
    )


def dcp_lens(
    lens: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    start: torch.Tensor | None = None,
    interleave_size: int = 1,
) -> torch.Tensor:
    n = lens.numel()
    out = torch.empty_like(lens)
    if n == 0:
        return out
    block = min(1024, triton.next_power_of_2(n))
    _dcp_lens_kernel[(triton.cdiv(n, block),)](
        lens,
        lens if start is None else start,
        out,
        n,
        dcp_size * interleave_size,
        dcp_rank * interleave_size,
        interleave_size,
        HAS_START=start is not None,
        BLOCK=block,
        num_warps=1 if block <= 256 else 4,
    )
    return out
