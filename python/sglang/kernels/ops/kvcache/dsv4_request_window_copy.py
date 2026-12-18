"""Copy packed request-window KV rows without materializing byte index grids."""

import torch
import triton
import triton.language as tl

_INDEX_DTYPES = (torch.int32, torch.int64)


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    lo = tensor.data_ptr()
    span = (
        sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
        + 1
    )
    return lo, lo + span * tensor.element_size()


def _tensors_may_alias(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_lo, a_hi = _byte_span(a)
    b_lo, b_hi = _byte_span(b)
    return a_lo < b_hi and b_lo < a_hi


def _validate_buffers(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    page_size: int,
    layout,
) -> tuple[torch.Tensor, torch.Tensor]:
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if src.ndim != 2 or dst.ndim != 2:
        raise ValueError(
            f"src and dst must be 2D paged buffers, got {src.shape} and {dst.shape}"
        )
    if src.element_size() != 1 or dst.element_size() != 1 or src.dtype != dst.dtype:
        raise ValueError(
            f"src and dst must be matching 1-byte dtypes, got {src.dtype} and {dst.dtype}"
        )
    if src.stride(-1) != 1 or dst.stride(-1) != 1:
        raise ValueError(
            f"src and dst must be inner-contiguous, got strides {src.stride()} and {dst.stride()}"
        )
    min_page_bytes = page_size * layout.bytes_per_token
    if src.shape[1] < min_page_bytes or dst.shape[1] < min_page_bytes:
        raise ValueError(
            f"paged buffer width must be >= {min_page_bytes}, got {src.shape[1]} and {dst.shape[1]}"
        )
    if src.device != dst.device:
        raise ValueError(
            f"src and dst must be on the same device, got {src.device} and {dst.device}"
        )
    return src.view(torch.uint8), dst.view(torch.uint8)


@triton.jit
def _row_offset(loc, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE):
    # Byte `col` of token `loc`'s data-then-scales, from its page start; padding is untouched.
    slot = loc % PAGE
    return tl.where(
        col < DATA,
        slot * DATA_STRIDE + col,
        SCALE_BASE + slot * SCALE_STRIDE + (col - DATA),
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
    STAGE: tl.constexpr = 0,
):
    row = tl.program_id(0).to(tl.int64)
    source = tl.load(src_loc + row * src_loc_stride).to(tl.int64)
    target = tl.load(dst_loc + row * dst_loc_stride).to(tl.int64)
    if source < 0 or target < 0:
        return
    col = tl.arange(0, BLOCK).to(tl.int64)
    row_bytes = DATA + SCALE
    mask = col < row_bytes
    if STAGE == 2:
        value = tl.load(src + row * row_bytes + col, mask=mask, other=0)
    else:
        source_offset = _row_offset(
            source, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
        )
        value = tl.load(
            src + (source // PAGE) * src_stride + source_offset,
            mask=mask,
            other=0,
        )
    if STAGE == 1:
        tl.store(dst + row * row_bytes + col, value, mask=mask)
    else:
        target_offset = _row_offset(
            target, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
        )
        tl.store(
            dst + (target // PAGE) * dst_stride + target_offset,
            value,
            mask=mask,
        )


def copy_packed_rows(src, dst, src_loc, dst_loc, *, page_size, layout):
    src_u8, dst_u8 = _validate_buffers(src, dst, page_size=page_size, layout=layout)
    if src_loc.ndim != 1 or dst_loc.ndim != 1:
        raise ValueError(
            f"src_loc and dst_loc must be 1D, got {src_loc.shape} and {dst_loc.shape}"
        )
    if src_loc.dtype not in _INDEX_DTYPES or dst_loc.dtype not in _INDEX_DTYPES:
        raise ValueError(
            f"src_loc and dst_loc must be int32/int64, got {src_loc.dtype} and {dst_loc.dtype}"
        )
    n = src_loc.numel()
    if dst_loc.numel() != n:
        raise ValueError(
            f"src_loc and dst_loc length mismatch: {n} vs {dst_loc.numel()}"
        )
    if src_loc.device != src.device or dst_loc.device != src.device:
        raise ValueError("src_loc and dst_loc must be on the same device as src/dst")
    if n == 0:
        return

    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    block = triton.next_power_of_2(layout.bytes_per_token)
    common = (
        src_loc.stride(0),
        dst_loc.stride(0),
        page_size,
        layout.data_bytes,
        layout.scale_bytes,
        data_stride,
        scale_base,
        scale_stride,
        block,
    )
    if _tensors_may_alias(src_u8, dst_u8):
        scratch = torch.empty(
            (n, layout.bytes_per_token), dtype=torch.uint8, device=src.device
        )
        _copy_packed_rows[(n,)](
            src_u8,
            scratch,
            src_loc,
            dst_loc,
            src_u8.stride(0),
            0,
            *common,
            STAGE=1,
            num_warps=4,
        )
        _copy_packed_rows[(n,)](
            scratch,
            dst_u8,
            src_loc,
            dst_loc,
            0,
            dst_u8.stride(0),
            *common,
            STAGE=2,
            num_warps=4,
        )
        return

    _copy_packed_rows[(n,)](
        src_u8,
        dst_u8,
        src_loc,
        dst_loc,
        src_u8.stride(0),
        dst_u8.stride(0),
        *common,
        STAGE=0,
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
    STAGE: tl.constexpr = 0,
):
    row = tl.program_id(0).to(tl.int64)
    # Discarded rows neither read KV nor write the shared sink row.
    if tl.load(keep + row * keep_stride):
        source = tl.load(src_loc + row * src_loc_stride).to(tl.int64)
        req_id = tl.load(req + row * req_stride).to(tl.int64)
        position = tl.load(pos + row * pos_stride).to(tl.int64)
        if source < 0 or req_id < 0 or position < 0:
            return
        col = tl.arange(0, BLOCK).to(tl.int64)
        row_bytes = DATA + SCALE
        mask = col < row_bytes
        if STAGE == 2:
            value = tl.load(src + row * row_bytes + col, mask=mask, other=0)
        else:
            source_offset = _row_offset(
                source, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
            )
            value = tl.load(
                src + (source // PAGE) * src_stride + source_offset,
                mask=mask,
                other=0,
            )
        if STAGE == 1:
            tl.store(dst + row * row_bytes + col, value, mask=mask)
        else:
            target = req_id * CAPACITY + position % CAPACITY
            target_offset = _row_offset(
                target, col, PAGE, DATA, DATA_STRIDE, SCALE_BASE, SCALE_STRIDE
            )
            tl.store(
                dst + (target // PAGE) * dst_stride + target_offset,
                value,
                mask=mask,
            )
            tl.store(tags + target * tags_stride, position.to(tags.dtype.element_ty))


def commit_packed_rows(src, dst, tags, window, *, page_size, capacity, layout):
    src_u8, dst_u8 = _validate_buffers(src, dst, page_size=page_size, layout=layout)
    if capacity <= 0:
        raise ValueError(f"capacity must be positive, got {capacity}")
    if tags.ndim != 1:
        raise ValueError(f"tags must be 1D, got {tags.shape}")
    if tags.dtype not in _INDEX_DTYPES:
        raise ValueError(f"tags must be int32/int64, got {tags.dtype}")

    write_loc = window.write_loc
    req = window.req
    pos = window.pos
    keep = window.commit_mask
    if write_loc.ndim != 1 or req.ndim != 1 or pos.ndim != 1 or keep.ndim != 1:
        raise ValueError(
            "window commit tensors must be 1D, got "
            f"{write_loc.shape}, {req.shape}, {pos.shape}, {keep.shape}"
        )
    if (
        write_loc.dtype not in _INDEX_DTYPES
        or req.dtype not in _INDEX_DTYPES
        or pos.dtype not in _INDEX_DTYPES
    ):
        raise ValueError(
            "write_loc, req, and pos must be int32/int64, got "
            f"{write_loc.dtype}, {req.dtype}, {pos.dtype}"
        )
    if keep.dtype != torch.bool:
        raise ValueError(f"commit_mask must be bool, got {keep.dtype}")
    n = write_loc.numel()
    if req.numel() != n or pos.numel() != n or keep.numel() != n:
        raise ValueError(
            "window commit tensor length mismatch: "
            f"write_loc={n}, req={req.numel()}, pos={pos.numel()}, commit_mask={keep.numel()}"
        )
    if not (
        tags.device
        == write_loc.device
        == req.device
        == pos.device
        == keep.device
        == src.device
    ):
        raise ValueError("all commit tensors must be on the same device as src/dst")
    if n == 0:
        return

    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    block = triton.next_power_of_2(layout.bytes_per_token)
    common = (
        tags.stride(0),
        write_loc.stride(0),
        req.stride(0),
        pos.stride(0),
        keep.stride(0),
        page_size,
        capacity,
        layout.data_bytes,
        layout.scale_bytes,
        data_stride,
        scale_base,
        scale_stride,
        block,
    )
    if _tensors_may_alias(src_u8, dst_u8):
        scratch = torch.empty(
            (n, layout.bytes_per_token), dtype=torch.uint8, device=src.device
        )
        _commit_packed_rows[(n,)](
            src_u8,
            scratch,
            tags,
            write_loc,
            req,
            pos,
            keep,
            src_u8.stride(0),
            0,
            *common,
            STAGE=1,
            num_warps=4,
        )
        _commit_packed_rows[(n,)](
            scratch,
            dst_u8,
            tags,
            write_loc,
            req,
            pos,
            keep,
            0,
            dst_u8.stride(0),
            *common,
            STAGE=2,
            num_warps=4,
        )
        return

    _commit_packed_rows[(n,)](
        src_u8,
        dst_u8,
        tags,
        write_loc,
        req,
        pos,
        keep,
        src_u8.stride(0),
        dst_u8.stride(0),
        *common,
        STAGE=0,
        num_warps=4,
    )
