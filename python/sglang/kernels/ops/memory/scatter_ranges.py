"""Copy many small byte ranges between device addresses in one launch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_ranges_kernel(
    src_ptrs,
    dst_ptrs,
    num_words,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    src = tl.load(src_ptrs + pid).to(tl.pointer_type(tl.int64))
    dst = tl.load(dst_ptrs + pid).to(tl.pointer_type(tl.int64))
    n = tl.load(num_words + pid)
    for start in range(0, n, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n
        tl.store(dst + offsets, tl.load(src + offsets, mask=mask), mask=mask)


def scatter_ranges(
    src_ptrs: torch.Tensor, dst_ptrs: torch.Tensor, sizes: torch.Tensor
) -> None:
    """Copy ``sizes[i]`` bytes from ``src_ptrs[i]`` to ``dst_ptrs[i]``.

    All three are int64 device tensors; every address and size must be a
    multiple of 8 bytes, and the ranges must not overlap.
    """
    if src_ptrs.numel() == 0:
        return
    _scatter_ranges_kernel[(src_ptrs.numel(),)](
        src_ptrs, dst_ptrs, sizes // 8, BLOCK=1024, num_warps=4
    )
