"""L70: FutureMap._stash scatters (bonus, top-k p/index, hidden rows, ...) in one Triton launch.

Each field is dst[indices[r]] = src[r].to(dst.dtype) over a contiguous row; the request pool
indices are distinct, so rows never collide. Same values as the advanced-index assignments."""

import torch
import triton
import triton.language as tl

_MAX_FIELDS = 6


@triton.jit
def _fused_stash_kernel(indices, dsts, srcs, row_elems, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    f = tl.program_id(1)
    dst_row = tl.load(indices + r).to(tl.int64)
    for i in tl.static_range(len(dsts)):
        if f == i:
            n = row_elems[i]
            dst = dsts[i]
            src = srcs[i]
            for start in range(0, n, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                m = offs < n
                v = tl.load(src + r * n + offs, mask=m)
                tl.store(dst + dst_row * n + offs, v.to(dst.dtype.element_ty), mask=m)


def fused_stash(indices: torch.Tensor, pairs) -> bool:
    """pairs: [(dst_buf [pool, ...], src [rows, ...])]. Returns False (nothing launched)
    when a field does not fit the fused layout; the caller then takes the torch path."""
    rows = indices.shape[0]
    if rows == 0 or not pairs or len(pairs) > _MAX_FIELDS or not indices.is_cuda:
        return False
    if indices.dtype not in (torch.int32, torch.int64) or not indices.is_contiguous():
        return False
    dsts, srcs, elems = [], [], []
    for dst, src in pairs:
        if (
            src.shape[0] != rows
            or src.device != indices.device
            or dst.device != indices.device
            or not dst.is_contiguous()
            or not src.is_contiguous()
            or tuple(dst.shape[1:]) != tuple(src.shape[1:])
            or dst.dtype.is_complex
            or src.dtype.is_complex
            or (dst.dtype.is_floating_point != src.dtype.is_floating_point)
        ):
            return False
        n = src[0].numel() if src.dim() > 1 else 1
        dsts.append(dst)
        srcs.append(src)
        elems.append(n)
    block = min(1024, triton.next_power_of_2(max(elems)))
    _fused_stash_kernel[(rows, len(dsts))](
        indices, tuple(dsts), tuple(srcs), tuple(elems), BLOCK=block, num_warps=4
    )
    return True
