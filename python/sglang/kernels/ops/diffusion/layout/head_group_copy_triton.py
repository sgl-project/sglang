# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

_MAX_INT32 = 2**31 - 1
_MIN_FAST_COPY_ROWS = 256
_MIN_FAST_COPY_WIDTH = 128
_MAX_FAST_COPY_WIDTH = 8192
_WARMED_COPY_KEYS: set[tuple[int, torch.dtype, int, bool]] = set()


@triton.jit(do_not_specialize=["rows"])
def _copy_head_groups_kernel(
    src_ptr,
    dst_ptr,
    rows,
    batch,
    width,
    stride_src_g,
    stride_src_b,
    stride_src_s,
    stride_dst_g,
    stride_dst_b,
    stride_dst_s,
    IDX64: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    group_batch = tl.program_id(1)
    g = group_batch // batch
    b = group_batch % batch
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_WIDTH)
    if IDX64:
        g = g.to(tl.int64)
        b = b.to(tl.int64)
        row = row.to(tl.int64)
    mask = (row[:, None] < rows) & (col[None, :] < width)
    src = (
        src_ptr
        + g * stride_src_g
        + b * stride_src_b
        + row[:, None] * stride_src_s
        + col[None, :]
    )
    dst = (
        dst_ptr
        + g * stride_dst_g
        + b * stride_dst_b
        + row[:, None] * stride_dst_s
        + col[None, :]
    )
    tl.store(dst, tl.load(src, mask=mask), mask=mask)


def copy_head_groups(src: torch.Tensor, dst: torch.Tensor) -> None:
    """``dst.copy_(src)`` for ``[group, batch, rows, width]`` views whose last dim
    is contiguous and whose other strides are arbitrary: one pass that moves the
    head groups of a sequence shard between per-group blocks and a token-major
    tensor (a same-device copy per block costs a launch and runs at a fraction
    of the bandwidth)."""
    if src.dim() != 4 or src.shape != dst.shape:
        raise ValueError(
            f"src {tuple(src.shape)} and dst {tuple(dst.shape)} must be the same 4D shape"
        )
    if src.stride(-1) != 1 or dst.stride(-1) != 1:
        raise ValueError("src and dst must be contiguous in the last dim")
    if src.dtype != dst.dtype or src.device != dst.device:
        raise ValueError("src and dst must share dtype and device")
    if src.numel() == 0:
        return
    groups, batch, rows, width = src.shape
    bound = lambda t: sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
    block_width = triton.next_power_of_2(width)
    block_rows = max(1, 8192 // block_width)
    idx64 = max(bound(src), bound(dst)) > _MAX_INT32
    with torch.get_device_module().device(src.device):
        _copy_head_groups_kernel[(triton.cdiv(rows, block_rows), groups * batch)](
            src,
            dst,
            rows,
            batch,
            width,
            *src.stride()[:3],
            *dst.stride()[:3],
            IDX64=idx64,
            BLOCK_ROWS=block_rows,
            BLOCK_WIDTH=block_width,
            num_warps=8,
        )
    if src.is_cuda:
        dev_idx = 0 if src.device.index is None else int(src.device.index)
        _WARMED_COPY_KEYS.add((dev_idx, src.dtype, block_width, idx64))


def contiguous_strided_rows(tensor: torch.Tensor) -> torch.Tensor:
    """Bit-exact ``tensor.contiguous()`` accelerated by ``copy_head_groups`` for
    2D/3D CUDA views whose trailing dimension is contiguous (e.g. Q/K/V slices
    of a fused QKV GEMM).

    Falls back to ``tensor.contiguous()`` on CPU, ROCm, autograd, torch.compile,
    small/unsupported layouts, or un-warmed CUDA stream capture.
    """
    if tensor.is_contiguous():
        return tensor
    if (
        not tensor.is_cuda
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or tensor.ndim not in (2, 3)
        or tensor.numel() == 0
        or tensor.stride(-1) != 1
        or any(s < 0 for s in tensor.stride())
    ):
        return tensor.contiguous()

    width = tensor.shape[-1]
    rows = tensor.shape[-2]
    if (
        width < _MIN_FAST_COPY_WIDTH
        or width > _MAX_FAST_COPY_WIDTH
        or rows < _MIN_FAST_COPY_ROWS
    ):
        return tensor.contiguous()

    batch = 1 if tensor.ndim == 2 else tensor.shape[0]
    src_b_stride = 0 if tensor.ndim == 2 else tensor.stride(0)
    src_s_stride = tensor.stride(-2)
    src_bound = (batch - 1) * src_b_stride + (rows - 1) * src_s_stride + width
    dst_bound = batch * rows * width
    block_width = triton.next_power_of_2(width)
    idx64 = max(src_bound, dst_bound) > _MAX_INT32
    dev_idx = 0 if tensor.device.index is None else int(tensor.device.index)
    warm_key = (dev_idx, tensor.dtype, block_width, idx64)
    if warm_key not in _WARMED_COPY_KEYS and torch.cuda.is_current_stream_capturing():
        return tensor.contiguous()

    src_4d = tensor.as_strided(
        (1, batch, rows, width),
        (0, src_b_stride, src_s_stride, 1),
        storage_offset=tensor.storage_offset(),
    )
    dst = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    copy_head_groups(src_4d, dst.view(1, batch, rows, width))
    return dst


def prebuild_copy_head_groups(widths, dtype: torch.dtype, device) -> None:
    """Compile ``copy_head_groups`` for row ``widths`` before they are first
    copied: its block width is a compile-time constant, so a width first met
    by a request would compile there. The specialization matches the real
    calls (batch 1, strides and width multiples of 16)."""
    for width in sorted(set(widths)):
        src = torch.zeros(1, 1, 1, width, dtype=dtype, device=device)
        copy_head_groups(src, torch.empty_like(src))


__all__ = [
    "contiguous_strided_rows",
    "copy_head_groups",
    "prebuild_copy_head_groups",
]
