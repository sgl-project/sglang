"""Offset/size-driven device memcpy kernel, migrated from
``sglang.srt.layers.dp_attention`` (RFC #29630, Phase 2.5).
"""

import functools

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["chunk_size", "dst_numel", "src_numel"])
def memcpy_triton_kernel(
    dst_ptr,
    src_ptr,
    offset_ptr,
    sz_ptr,
    offset_src: tl.constexpr,
    chunk_size,  # multiplied for offset and sz
    dst_numel,
    src_numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    chunk_size64 = tl.cast(chunk_size, tl.int64)
    dst_numel64 = tl.cast(dst_numel, tl.int64)
    src_numel64 = tl.cast(src_numel, tl.int64)
    raw_offset = tl.load(offset_ptr).to(tl.int64) * chunk_size64
    raw_sz = tl.load(sz_ptr).to(tl.int64) * chunk_size64

    # Clamp copy bounds against both buffers (matching memcpy_cpu) so a
    # mismatched device count or trailing BLOCK_SIZE lanes never access OOB.
    valid_offset = raw_offset >= 0
    offset = tl.where(valid_offset, raw_offset, 0)
    clamped_sz = tl.maximum(raw_sz, 0)
    if offset_src:
        avail_src = tl.maximum(src_numel64 - offset, 0)
        eff_sz = tl.minimum(clamped_sz, tl.minimum(avail_src, dst_numel64))
    else:
        avail_dst = tl.maximum(dst_numel64 - offset, 0)
        eff_sz = tl.minimum(clamped_sz, tl.minimum(src_numel64, avail_dst))
    eff_sz = tl.where(valid_offset, eff_sz, 0)

    start_index = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = start_index + offs < eff_sz

    if offset_src:
        data = tl.load(src_ptr + offset + start_index + offs, mask=mask)
        tl.store(dst_ptr + start_index + offs, data, mask=mask)
    else:
        data = tl.load(src_ptr + start_index + offs, mask=mask)
        tl.store(dst_ptr + offset + start_index + offs, data, mask=mask)


def prod(x):
    return functools.reduce(lambda a, b: a * b, x, 1)


def memcpy_triton(dst, src, dim, offset, sz, offset_src):
    dst_numel = dst.numel()
    src_numel = src.numel()
    max_size = min(src_numel, dst_numel)
    assert dim == 0, "dim != 0 unsupported"
    assert src.shape[1:] == dst.shape[1:], "src and dst must have same shape"
    if max_size == 0:
        return
    chunk_size = prod(src.shape[1:])
    BLOCK_SIZE = 8192
    grid = (triton.cdiv(max_size, BLOCK_SIZE),)

    memcpy_triton_kernel[grid](
        dst,
        src,
        offset,
        sz,
        offset_src,
        chunk_size,
        dst_numel,
        src_numel,
        BLOCK_SIZE,
    )
