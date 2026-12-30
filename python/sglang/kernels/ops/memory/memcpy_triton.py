"""Offset/size-driven device memcpy kernel, migrated from
``sglang.srt.layers.dp_attention`` (RFC #29630, Phase 2.5).
"""

import functools

import triton
import triton.language as tl

from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported

# Enabled on gfx95x (MI355X) and gfx1250; other GPUs keep fill_(0) plus a 4-warp copy.
_USE_FUSED_ZERO_REST = is_gfx95_supported() or is_gfx1250_supported()


@triton.jit(do_not_specialize=["dst_rows", "src_rows"])
def memcpy_triton_kernel(
    dst_ptr,
    src_ptr,
    offset_ptr,
    sz_ptr,
    offset_src: tl.constexpr,
    chunk_size,  # multiplied for offset and sz
    BLOCK_SIZE: tl.constexpr,
    ZERO_REST: tl.constexpr = False,
    dst_rows=0,
    src_rows=0,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    offset = tl.load(offset_ptr).to(tl.int64) * chunk_size
    sz = tl.load(sz_ptr).to(tl.int64) * chunk_size

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    if ZERO_REST:
        dst_numel = tl.cast(dst_rows, tl.int64) * chunk_size
        src_numel = tl.cast(src_rows, tl.int64) * chunk_size
        dst_mask = offs < dst_numel
        if offset_src:
            src_offs = offs + offset
            copied = offs < sz
        else:
            src_offs = offs - offset
            copied = (offs >= offset) & (offs < offset + sz)
        # Under CP the count can exceed the rows this rank holds in src.
        copied = copied & (src_offs < src_numel)
        data = tl.load(src_ptr + src_offs, mask=copied & dst_mask, other=0)
        tl.store(dst_ptr + offs, data, mask=dst_mask)
    elif offset_src:
        mask = offs < sz
        data = tl.load(src_ptr + offset + offs, mask=mask)
        tl.store(dst_ptr + offs, data, mask=mask)
    else:
        mask = offs < sz
        data = tl.load(src_ptr + offs, mask=mask)
        tl.store(dst_ptr + offset + offs, data, mask=mask)


def prod(x):
    return functools.reduce(lambda a, b: a * b, x, 1)


def memcpy_triton(dst, src, dim, offset, sz, offset_src, zero_rest=False):
    """Copy ``sz`` rows from ``src[offset:]`` to ``dst`` (``offset_src``) or from
    ``src`` to ``dst[offset:]``. ``zero_rest`` also zeroes every other row of ``dst``."""
    assert dim == 0, "dim != 0 unsupported"
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same shape"
    if zero_rest and not _USE_FUSED_ZERO_REST:
        dst.fill_(0)
        zero_rest = False
    grid_elems = dst.numel() if zero_rest else min(src.numel(), dst.numel())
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
        ZERO_REST=zero_rest,
        dst_rows=dst.shape[0],
        src_rows=src.shape[0],
        num_warps=8 if _USE_FUSED_ZERO_REST else 4,
    )


@triton.jit
def move_rows_zero_pad_kernel(
    dst_ptr,
    src_ptr,
    add_ptr,
    offset_ptr,
    sz_ptr,
    chunk_size: tl.int64,  # multiplied for offset and sz
    dst_size: tl.int64,
    src_size: tl.int64,
    OFFSET_SRC: tl.constexpr,
    HAS_ADD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    offset = tl.load(offset_ptr).to(tl.int64) * chunk_size
    sz = tl.load(sz_ptr).to(tl.int64) * chunk_size

    dst_index = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_dst = dst_index < dst_size
    if OFFSET_SRC:
        # src[offset:] → dst[0:]
        moved = dst_index
        src_index = dst_index + offset
    else:
        # src[0:] → dst[offset:]
        moved = dst_index - offset
        src_index = moved
    live = in_dst & (moved >= 0) & (moved < sz) & (src_index < src_size)

    data = tl.load(src_ptr + src_index, mask=live, other=0)
    if HAS_ADD:
        # The sum of two bf16 / fp16 values, rounded once, as torch's add.
        addend = tl.load(add_ptr + src_index, mask=live, other=0)
        data = (data.to(tl.float32) + addend.to(tl.float32)).to(
            dst_ptr.dtype.element_ty
        )
    tl.store(dst_ptr + dst_index, data, mask=in_dst)


def move_rows_zero_pad(dst, src, offset, sz, offset_src, addend=None):
    """``dst.fill_(0)`` then ``memcpy_triton(dst, src, 0, offset, sz, offset_src)``
    in one launch. With ``addend`` (shaped as ``src``, floating point) the rows
    written are ``src + addend``."""
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same shape"
    assert src.dtype == dst.dtype
    if addend is not None:
        assert addend.shape == src.shape and addend.dtype == src.dtype
        assert src.dtype.is_floating_point and src.dtype.itemsize <= 4
    if dst.numel() == 0:
        return
    BLOCK_SIZE = 8192
    grid = (triton.cdiv(dst.numel(), BLOCK_SIZE),)

    move_rows_zero_pad_kernel[grid](
        dst,
        src,
        src if addend is None else addend,
        offset,
        sz,
        prod(src.shape[1:]),
        dst.numel(),
        src.numel(),
        OFFSET_SRC=offset_src,
        HAS_ADD=addend is not None,
        BLOCK_SIZE=BLOCK_SIZE,
    )
