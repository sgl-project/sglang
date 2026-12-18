"""Offset/size-driven device memcpy kernel, migrated from
``sglang.srt.layers.dp_attention`` (RFC #29630, Phase 2.5).
"""

import functools

import triton
import triton.language as tl


@triton.jit
def memcpy_triton_kernel(
    dst_ptr,
    src_ptr,
    offset_ptr,
    sz_ptr,
    offset_src: tl.constexpr,
    chunk_size,  # multiplied for offset and sz
    BLOCK_SIZE: tl.constexpr,
    ZERO_TAIL: tl.constexpr = False,
    dst_numel: tl.int64 = 0,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    offset = tl.load(offset_ptr).to(tl.int64) * chunk_size
    sz = tl.load(sz_ptr).to(tl.int64) * chunk_size

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < sz

    if offset_src:
        if ZERO_TAIL:
            dst_mask = offs < dst_numel
            data = tl.load(src_ptr + offset + offs, mask=mask & dst_mask, other=0)
            tl.store(dst_ptr + offs, data, mask=dst_mask)
        else:
            data = tl.load(src_ptr + offset + offs, mask=mask)
            tl.store(dst_ptr + offs, data, mask=mask)
    else:
        data = tl.load(src_ptr + offs, mask=mask)
        tl.store(dst_ptr + offset + offs, data, mask=mask)


def prod(x):
    return functools.reduce(lambda a, b: a * b, x, 1)


def memcpy_triton(dst, src, dim, offset, sz, offset_src, zero_tail=False):
    assert dim == 0, "dim != 0 unsupported"
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same shape"
    assert not (zero_tail and not offset_src), "zero_tail requires offset_src=True"
    grid_elems = dst.numel() if zero_tail else min(src.numel(), dst.numel())
    if grid_elems == 0:
        return
    chunk_size = prod(src.shape[1:])
    BLOCK_SIZE = 8192
    grid = (triton.cdiv(grid_elems, BLOCK_SIZE),)

    memcpy_triton_kernel[grid](
        dst,
        src,
        offset,
        sz,
        offset_src,
        chunk_size,
        BLOCK_SIZE,
        ZERO_TAIL=zero_tail,
        dst_numel=dst.numel(),
    )
