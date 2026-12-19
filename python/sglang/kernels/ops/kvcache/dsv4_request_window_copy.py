"""Copy packed request-window KV rows without materializing byte index grids."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row_offset(loc, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE):
    # Byte `col` of token `loc`'s data-then-scales, from its page start; padding is untouched.
    slot = loc % PAGE
    return tl.where(
        col < DATA,
        slot * DATA_STRIDE + col,
        SCALE_BASE + slot * SCALE_STRIDE + col - DATA,
    )


@triton.jit
def _copy_packed_rows(
    src,
    dst,
    src_loc,
    dst_loc,
    src_stride,
    dst_stride,
    src_loc_stride,
    dst_loc_stride,
    PAGE: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    source = tl.load(src_loc + row * src_loc_stride).to(tl.int64)
    target = tl.load(dst_loc + row * dst_loc_stride).to(tl.int64)
    if source < 0 or target < 0:
        return
    col = tl.arange(0, BLOCK).to(tl.int64)
    source_offset = _row_offset(
        source, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
    )
    target_offset = _row_offset(
        target, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
    )
    value = tl.load(
        src + (source // PAGE) * src_stride + source_offset,
        mask=col < DATA + SCALE,
        other=0,
    )
    tl.store(
        dst + (target // PAGE) * dst_stride + target_offset,
        value,
        mask=col < DATA + SCALE,
    )


@triton.jit
def _gather_packed_rows(
    src,
    scratch,
    src_loc,
    dst_loc,
    src_stride,
    scratch_stride,
    src_loc_stride,
    dst_loc_stride,
    PAGE: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    source = tl.load(src_loc + row * src_loc_stride).to(tl.int64)
    target = tl.load(dst_loc + row * dst_loc_stride).to(tl.int64)
    if source < 0 or target < 0:
        return
    col = tl.arange(0, BLOCK).to(tl.int64)
    mask = col < DATA + SCALE
    source_offset = _row_offset(
        source, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
    )
    value = tl.load(
        src + (source // PAGE) * src_stride + source_offset,
        mask=mask,
        other=0,
    )
    tl.store(scratch + row * scratch_stride + col, value, mask=mask)


@triton.jit
def _scatter_packed_rows(
    scratch,
    dst,
    src_loc,
    dst_loc,
    scratch_stride,
    dst_stride,
    src_loc_stride,
    dst_loc_stride,
    PAGE: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    source = tl.load(src_loc + row * src_loc_stride).to(tl.int64)
    target = tl.load(dst_loc + row * dst_loc_stride).to(tl.int64)
    if source < 0 or target < 0:
        return
    col = tl.arange(0, BLOCK).to(tl.int64)
    mask = col < DATA + SCALE
    value = tl.load(scratch + row * scratch_stride + col, mask=mask, other=0)
    target_offset = _row_offset(
        target, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
    )
    tl.store(
        dst + (target // PAGE) * dst_stride + target_offset,
        value,
        mask=mask,
    )


def _buffers_may_alias(src: torch.Tensor, dst: torch.Tensor) -> bool:
    if src.device != dst.device:
        return False
    return src.untyped_storage().data_ptr() == dst.untyped_storage().data_ptr()


def copy_packed_rows(src, dst, src_loc, dst_loc, *, page_size, layout):
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if src.ndim != 2 or dst.ndim != 2:
        raise ValueError(
            f"src and dst must be 2D [num_pages, page_bytes], got {src.shape} and {dst.shape}"
        )
    if src.stride(-1) != 1 or dst.stride(-1) != 1:
        raise ValueError(
            f"src and dst inner dim must be contiguous, got strides {src.stride()} and {dst.stride()}"
        )
    if src_loc.ndim != 1 or dst_loc.ndim != 1:
        raise ValueError(
            f"src_loc and dst_loc must be 1D, got {src_loc.shape} and {dst_loc.shape}"
        )
    n = src_loc.numel()
    if dst_loc.numel() != n:
        raise ValueError(
            f"src_loc and dst_loc length mismatch: {n} vs {dst_loc.numel()}"
        )
    if n == 0 or layout.bytes_per_token == 0:
        return

    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    block = triton.next_power_of_2(layout.bytes_per_token)
    if _buffers_may_alias(src, dst) and n > 1:
        # Two-pass gather->scatter avoids concurrent CTA WAR/RAW data races when
        # src and dst alias (e.g., overlapping in-place slot compaction/shifts)
        # while remaining CUDA-graph-capture safe.
        scratch = torch.empty(
            (n, layout.bytes_per_token), dtype=src.dtype, device=src.device
        )
        _gather_packed_rows[(n,)](
            src,
            scratch,
            src_loc,
            dst_loc,
            src.stride(0),
            scratch.stride(0),
            src_loc.stride(0),
            dst_loc.stride(0),
            page_size,
            layout.data_bytes,
            layout.scale_bytes,
            data_stride,
            scale_base,
            scale_stride,
            block,
            num_warps=4,
        )
        _scatter_packed_rows[(n,)](
            scratch,
            dst,
            src_loc,
            dst_loc,
            scratch.stride(0),
            dst.stride(0),
            src_loc.stride(0),
            dst_loc.stride(0),
            page_size,
            layout.data_bytes,
            layout.scale_bytes,
            data_stride,
            scale_base,
            scale_stride,
            block,
            num_warps=4,
        )
        return

    _copy_packed_rows[(n,)](
        src,
        dst,
        src_loc,
        dst_loc,
        src.stride(0),
        dst.stride(0),
        src_loc.stride(0),
        dst_loc.stride(0),
        page_size,
        layout.data_bytes,
        layout.scale_bytes,
        data_stride,
        scale_base,
        scale_stride,
        block,
        num_warps=4,
    )


@triton.jit
def _commit_packed_rows(
    src,
    dst,
    tags,
    src_loc,
    req,
    pos,
    keep,
    src_stride,
    dst_stride,
    tags_stride,
    src_loc_stride,
    req_stride,
    pos_stride,
    keep_stride,
    PAGE: tl.constexpr,
    CAPACITY: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    DATA_STRIDE: tl.constexpr,
    SCALE_BASE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # Discarded rows neither read KV nor write the shared sink row.
    if tl.load(keep + row * keep_stride):
        source = tl.load(src_loc + row * src_loc_stride).to(tl.int64)
        position = tl.load(pos + row * pos_stride).to(tl.int64)
        req_id = tl.load(req + row * req_stride).to(tl.int64)
        valid = (source >= 0) & (req_id >= 0)
        if valid & (position >= 0):
            target = req_id * CAPACITY + position % CAPACITY
            col = tl.arange(0, BLOCK).to(tl.int64)
            source_offset = _row_offset(
                source, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
            )
            target_offset = _row_offset(
                target, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
            )
            value = tl.load(
                src + (source // PAGE) * src_stride + source_offset,
                mask=col < DATA + SCALE,
                other=0,
            )
            tl.store(
                dst + (target // PAGE) * dst_stride + target_offset,
                value,
                mask=col < DATA + SCALE,
            )
            tl.store(tags + target * tags_stride, position)


def commit_packed_rows(src, dst, tags, window, *, page_size, capacity, layout):
    if page_size <= 0 or capacity <= 0:
        raise ValueError(
            f"page_size and capacity must be positive, got {page_size} and {capacity}"
        )
    if src.ndim != 2 or dst.ndim != 2:
        raise ValueError(
            f"src and dst must be 2D [num_pages, page_bytes], got {src.shape} and {dst.shape}"
        )
    if src.stride(-1) != 1 or dst.stride(-1) != 1:
        raise ValueError(
            f"src and dst inner dim must be contiguous, got strides {src.stride()} and {dst.stride()}"
        )
    n = window.write_loc.numel()
    if (
        window.req.numel() != n
        or window.pos.numel() != n
        or window.commit_mask.numel() != n
    ):
        raise ValueError(
            "window tensor length mismatch: "
            f"write_loc={n}, req={window.req.numel()}, pos={window.pos.numel()}, "
            f"commit_mask={window.commit_mask.numel()}"
        )
    if n == 0 or layout.bytes_per_token == 0:
        return

    _commit_packed_rows[(n,)](
        src,
        dst,
        tags,
        window.write_loc,
        window.req,
        window.pos,
        window.commit_mask,
        src.stride(0),
        dst.stride(0),
        tags.stride(0),
        window.write_loc.stride(0),
        window.req.stride(0),
        window.pos.stride(0),
        window.commit_mask.stride(0),
        page_size,
        capacity,
        layout.data_bytes,
        layout.scale_bytes,
        *layout.row_addressing(page_size),
        triton.next_power_of_2(layout.bytes_per_token),
        num_warps=4,
    )
