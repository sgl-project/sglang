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
):
    pid = tl.program_id(axis=0).to(tl.int64)
    offset = tl.load(offset_ptr).to(tl.int64) * chunk_size
    sz = tl.load(sz_ptr).to(tl.int64) * chunk_size

    start_index = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = start_index + offs < sz

    if offset_src:
        data = tl.load(src_ptr + offset + start_index + offs, mask=mask)
        tl.store(dst_ptr + start_index + offs, data, mask=mask)
    else:
        data = tl.load(src_ptr + start_index + offs, mask=mask)
        tl.store(dst_ptr + offset + start_index + offs, data, mask=mask)


def prod(x):
    return functools.reduce(lambda a, b: a * b, x, 1)


def memcpy_triton(dst, src, dim, offset, sz, offset_src):
    max_size = min(src.numel(), dst.numel())
    assert dim == 0, "dim != 0 unsupported"
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same shape"
    chunk_size = prod(src.shape[1:])
    BLOCK_SIZE = 8192
    grid = (triton.cdiv(max_size, BLOCK_SIZE),)

    memcpy_triton_kernel[grid](dst, src, offset, sz, offset_src, chunk_size, BLOCK_SIZE)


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
