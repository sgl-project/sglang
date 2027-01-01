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
    add_ptr=None,
    HAS_ADD: tl.constexpr = False,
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
        if HAS_ADD:
            # Rounded once to the dtype of dst, as torch's add.
            addend = tl.load(add_ptr + src_offs, mask=copied & dst_mask, other=0)
            data = (data.to(tl.float32) + addend.to(tl.float32)).to(
                dst_ptr.dtype.element_ty
            )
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


def memcpy_triton(dst, src, dim, offset, sz, offset_src, zero_rest=False, addend=None):
    """Copy ``sz`` rows from ``src[offset:]`` to ``dst`` (``offset_src``) or from
    ``src`` to ``dst[offset:]``. ``zero_rest`` also zeroes every other row of ``dst``.
    With ``addend`` (floating point, at most 32 bits, laid out as ``src``) the rows
    copied are ``src + addend``; ``src`` is left as it is."""
    assert dim == 0, "dim != 0 unsupported"
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same shape"
    if addend is not None:
        assert addend.shape == src.shape and addend.dtype == src.dtype
        assert addend.stride() == src.stride()
        assert src.dtype.is_floating_point and src.dtype.itemsize <= 4
        if not (zero_rest and _USE_FUSED_ZERO_REST):
            src = src + addend
            addend = None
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
        add_ptr=addend,
        HAS_ADD=addend is not None,
        num_warps=8 if _USE_FUSED_ZERO_REST else 4,
    )
