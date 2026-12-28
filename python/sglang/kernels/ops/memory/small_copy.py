import torch
import triton
import triton.language as tl


# Triton's do_not_specialize does not reach the ints inside a tuple argument: each is
# still keyed (1 becomes a constexpr, a multiple of 16 is its own variant), so a copy of
# bs rows compiled one kernel for bs == 1, another for the first other bs and a third at
# bs % 16 == 0. try_small_copy passes every size, column count and stride as 16 * v + 3
# (odd and never 1, the trick write_host_ints uses) and the kernel takes v back with >> 4.
@triton.jit
def _small_copy_kernel(
    sources,
    destinations,
    sizes,
    cols,
    source_strides,
    dest_strides,
    BIT_WIDTHS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    field = tl.program_id(0)
    offsets = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    for i in tl.static_range(len(BIT_WIDTHS)):
        if field == i:
            size = sizes[i] >> 4
            col = cols[i] >> 4
            src_stride0 = source_strides[i][0] >> 4
            src_stride1 = source_strides[i][1] >> 4
            dst_stride0 = dest_strides[i][0] >> 4
            dst_stride1 = dest_strides[i][1] >> 4
            src_offset = offsets // col * src_stride0 + offsets % col * src_stride1
            dst_offset = offsets // col * dst_stride0 + offsets % col * dst_stride1
            src = sources[i]
            dst = destinations[i]
            if BIT_WIDTHS[i] == 8:
                src = src.to(tl.pointer_type(tl.uint8))
                dst = dst.to(tl.pointer_type(tl.uint8))
            elif BIT_WIDTHS[i] == 16:
                src = src.to(tl.pointer_type(tl.uint16))
                dst = dst.to(tl.pointer_type(tl.uint16))
            elif BIT_WIDTHS[i] == 32:
                src = src.to(tl.pointer_type(tl.uint32))
                dst = dst.to(tl.pointer_type(tl.uint32))
            elif BIT_WIDTHS[i] == 64:
                src = src.to(tl.pointer_type(tl.uint64))
                dst = dst.to(tl.pointer_type(tl.uint64))
            values = tl.load(src + src_offset, offsets < size, other=0)
            tl.store(dst + dst_offset, values, offsets < size)


def try_small_copy(dsts, srcs):
    if len(dsts) < 2 or len(dsts) != len(srcs):
        return False
    supported = (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
    device = dsts[0].device
    if device.type != "cuda":
        return False
    sizes, cols, src_strides, dst_strides, bit_widths = [], [], [], [], []
    src_ranges, dst_ranges = [], []
    for dst, src in zip(dsts, srcs):
        if (
            dst.dtype not in supported
            or src.dtype not in supported
            or dst.device != device
            or src.device != device
            or dst.shape != src.shape
            or dst.ndim not in (1, 2)
            or dst.numel() > 8192
            or dst.requires_grad
            or src.requires_grad
            or src.is_neg()
            or dst.is_neg()
        ):
            return False
        same_dtype = dst.dtype == src.dtype
        if not same_dtype and not (
            dst.dtype in (torch.int32, torch.int64)
            and src.dtype in (torch.int32, torch.int64)
        ):
            return False
        n = dst.numel()
        c = max(dst.shape[-1], 1)
        ds = dst.stride() if dst.ndim == 2 else (0, dst.stride(0))
        ss = src.stride() if src.ndim == 2 else (0, src.stride(0))
        if ds[1] <= 0 or (dst.ndim == 2 and ds[0] < c * ds[1]):
            return False
        # Encoded for the kernel (see _small_copy_kernel).
        sizes.append(16 * n + 3)
        cols.append(16 * c + 3)
        src_strides.append((16 * ss[0] + 3, 16 * ss[1] + 3))
        dst_strides.append((16 * ds[0] + 3, 16 * ds[1] + 3))
        bit_widths.append(dst.element_size() * 8 if same_dtype else 0)
        for tensor, ranges in ((src, src_ranges), (dst, dst_ranges)):
            first = tensor.data_ptr()
            extent = (
                (sum((d - 1) * s for d, s in zip(tensor.shape, tensor.stride())) + 1)
                * tensor.element_size()
                if n
                else 0
            )
            ranges.append((first, first + extent))
    for i, (first, last) in enumerate(dst_ranges):
        for j, (other_first, other_last) in enumerate(src_ranges):
            if first < other_last and other_first < last:
                if (
                    i != j
                    or dsts[i].data_ptr() != srcs[i].data_ptr()
                    or dsts[i].stride() != srcs[i].stride()
                    or dsts[i].dtype != srcs[i].dtype
                ):
                    return False
        for other_first, other_last in dst_ranges[:i]:
            if first < other_last and other_first < last:
                return False
    largest = max(sizes) >> 4
    if largest:
        _small_copy_kernel[(len(dsts), triton.cdiv(largest, 256))](
            tuple(srcs),
            tuple(dsts),
            tuple(sizes),
            tuple(cols),
            tuple(src_strides),
            tuple(dst_strides),
            tuple(bit_widths),
            BLOCK=256,
        )
    return True


@triton.jit
def _write_host_ints_kernel(destinations, encoded):
    for i in tl.static_range(len(encoded)):
        for j in tl.static_range(len(encoded[i])):
            tl.store(destinations[i] + j, encoded[i][j] >> 4)


def write_host_ints(dsts, values):
    """Write host integer lists into small 1-D CUDA tensors with one launch.

    The values travel as kernel arguments, so unlike a host-to-device copy the
    write never waits on a copy engine behind other transfers.
    """
    if len(dsts) != len(values):
        raise ValueError(
            f"write_host_ints got {len(dsts)} tensors and {len(values)} value lists"
        )
    for dst, row in zip(dsts, values):
        if (
            dst.device.type != "cuda"
            or dst.dtype not in (torch.int32, torch.int64)
            or dst.ndim != 1
            or not dst.is_contiguous()
            or dst.numel() != len(row)
        ):
            raise ValueError(
                "write_host_ints needs contiguous 1-D int32/int64 CUDA tensors "
                f"matching the value counts; got {dst.dtype} {tuple(dst.shape)} "
                f"on {dst.device} for {len(row)} values"
            )
    # Triton keys a compiled kernel on every int inside a tuple argument (equal to
    # 1, divisible by 16) even under do_not_specialize. 16 * v + 3 is odd and never
    # 1, so one compiled kernel serves all values of a given shape.
    encoded = tuple(tuple(16 * int(v) + 3 for v in row) for row in values)
    _write_host_ints_kernel[(1,)](tuple(dsts), encoded, num_warps=1)


def host_ints_to_device(values_lists, dtype: torch.dtype, device) -> list:
    """``[torch.tensor(v, dtype=dtype).to(device) for v in values_lists]`` in one launch.

    Empty lists give empty tensors and no write.
    """
    outs = [torch.empty(len(v), dtype=dtype, device=device) for v in values_lists]
    nonempty = [(o, v) for o, v in zip(outs, values_lists) if len(v)]
    if nonempty:
        write_host_ints(
            tuple(o for o, _ in nonempty),
            tuple(tuple(int(x) for x in v) for _, v in nonempty),
        )
    return outs


@triton.jit
def _gather_at_host_positions_kernel(
    mapping, stride0, stride1, row_indices, out, encoded_pos
):
    for i in tl.static_range(len(encoded_pos)):
        pos = encoded_pos[i] >> 4
        row = tl.load(row_indices + i).to(tl.int64)
        # mapping[row, clamp(pos, 0)], masked to 0 where pos < 0.
        v = tl.load(mapping + row * stride0 + tl.maximum(pos, 0).to(tl.int64) * stride1)
        v = tl.where(pos >= 0, v, tl.zeros_like(v))
        tl.store(out + i, v)


def gather_at_host_positions(mapping, row_indices, positions):
    """``torch.where(pos >= 0, mapping[row_indices, pos.clamp(min=0)], 0)`` for a host
    list ``positions``, in one launch with the positions as kernel arguments.

    Returns None when the shapes do not fit (the caller keeps its own path).
    """
    n = len(positions)
    if (
        n == 0
        or n > 64
        or mapping.dim() != 2
        or not mapping.is_cuda
        or mapping.dtype not in (torch.int32, torch.int64)
        or row_indices.dim() != 1
        or row_indices.shape[0] != n
        or not row_indices.is_cuda
    ):
        return None
    out = torch.empty(n, dtype=mapping.dtype, device=mapping.device)
    # Same encoding as write_host_ints: one compiled kernel per n.
    encoded = tuple(16 * int(p) + 3 for p in positions)
    _gather_at_host_positions_kernel[(1,)](
        mapping,
        mapping.stride(0),
        mapping.stride(1),
        row_indices,
        out,
        encoded,
        num_warps=1,
    )
    return out
