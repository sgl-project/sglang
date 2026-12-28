import torch
import triton
import triton.language as tl


# Triton's do_not_specialize does not reach the ints inside a tuple argument: each is
# still keyed (1 becomes a constexpr, a multiple of 16 is its own variant), so a copy of
# bs rows compiled one kernel for bs == 1, another for the first other bs and a third at
# bs % 16 == 0. try_small_copy passes every size, column count and stride as 16 * v + 3
# (odd and never 1, the trick write_host_ints uses) and the kernel takes v back with >> 4.
@triton.jit
def _copy_small_field(
    src,
    dst,
    size,
    col,
    src_stride0,
    src_stride1,
    dst_stride0,
    dst_stride1,
    offsets,
    BIT_WIDTH: tl.constexpr,
):
    # One field of try_small_copy; every int argument is encoded as 16 * v + 3.
    size = size >> 4
    col = col >> 4
    row = offsets // col
    column = offsets % col
    src_offset = row * (src_stride0 >> 4) + column * (src_stride1 >> 4)
    dst_offset = row * (dst_stride0 >> 4) + column * (dst_stride1 >> 4)
    if BIT_WIDTH == 8:
        src = src.to(tl.pointer_type(tl.uint8))
        dst = dst.to(tl.pointer_type(tl.uint8))
    elif BIT_WIDTH == 16:
        src = src.to(tl.pointer_type(tl.uint16))
        dst = dst.to(tl.pointer_type(tl.uint16))
    elif BIT_WIDTH == 32:
        src = src.to(tl.pointer_type(tl.uint32))
        dst = dst.to(tl.pointer_type(tl.uint32))
    elif BIT_WIDTH == 64:
        src = src.to(tl.pointer_type(tl.uint64))
        dst = dst.to(tl.pointer_type(tl.uint64))
    values = tl.load(src + src_offset, offsets < size, other=0)
    tl.store(dst + dst_offset, values, offsets < size)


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
            _copy_small_field(
                sources[i],
                destinations[i],
                sizes[i],
                cols[i],
                source_strides[i][0],
                source_strides[i][1],
                dest_strides[i][0],
                dest_strides[i][1],
                offsets,
                BIT_WIDTHS[i],
            )


_SMALL_COPY_DTYPES = (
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


def _byte_range(tensor):
    first = tensor.data_ptr()
    extent = (
        (sum((d - 1) * s for d, s in zip(tensor.shape, tensor.stride())) + 1)
        * tensor.element_size()
        if tensor.numel()
        else 0
    )
    return first, first + extent


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _plan_small_copy(dsts, srcs, min_fields):
    """try_small_copy's acceptance rules and encoded launch arguments.

    Returns ``(args, ranges)``, ``args`` being the kernel's tuple arguments after the
    pointers and ``ranges`` the byte ranges of every source and destination, or None
    when the copy does not qualify.
    """
    if len(dsts) < min_fields or len(dsts) != len(srcs):
        return None
    device = dsts[0].device
    if device.type != "cuda":
        return None
    sizes, cols, src_strides, dst_strides, bit_widths = [], [], [], [], []
    src_ranges, dst_ranges = [], []
    for dst, src in zip(dsts, srcs):
        if (
            dst.dtype not in _SMALL_COPY_DTYPES
            or src.dtype not in _SMALL_COPY_DTYPES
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
            return None
        same_dtype = dst.dtype == src.dtype
        if not same_dtype and not (
            dst.dtype in (torch.int32, torch.int64)
            and src.dtype in (torch.int32, torch.int64)
        ):
            return None
        n = dst.numel()
        c = max(dst.shape[-1], 1)
        ds = dst.stride() if dst.ndim == 2 else (0, dst.stride(0))
        ss = src.stride() if src.ndim == 2 else (0, src.stride(0))
        if ds[1] <= 0 or (dst.ndim == 2 and ds[0] < c * ds[1]):
            return None
        # Encoded for the kernel (see _small_copy_kernel).
        sizes.append(16 * n + 3)
        cols.append(16 * c + 3)
        src_strides.append((16 * ss[0] + 3, 16 * ss[1] + 3))
        dst_strides.append((16 * ds[0] + 3, 16 * ds[1] + 3))
        bit_widths.append(dst.element_size() * 8 if same_dtype else 0)
        src_ranges.append(_byte_range(src))
        dst_ranges.append(_byte_range(dst))
    for i, dst_range in enumerate(dst_ranges):
        for j, src_range in enumerate(src_ranges):
            if _overlaps(dst_range, src_range):
                if (
                    i != j
                    or dsts[i].data_ptr() != srcs[i].data_ptr()
                    or dsts[i].stride() != srcs[i].stride()
                    or dsts[i].dtype != srcs[i].dtype
                ):
                    return None
        for other in dst_ranges[:i]:
            if _overlaps(dst_range, other):
                return None
    args = (
        tuple(sizes),
        tuple(cols),
        tuple(src_strides),
        tuple(dst_strides),
        tuple(bit_widths),
    )
    return args, src_ranges + dst_ranges


def try_small_copy(dsts, srcs):
    plan = _plan_small_copy(dsts, srcs, min_fields=2)
    if plan is None:
        return False
    (sizes, cols, src_strides, dst_strides, bit_widths), _ = plan
    largest = max(sizes) >> 4
    if largest:
        _small_copy_kernel[(len(dsts), triton.cdiv(largest, 256))](
            tuple(srcs),
            tuple(dsts),
            sizes,
            cols,
            src_strides,
            dst_strides,
            bit_widths,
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


def host_position_gather_fits(mapping, row_indices, n) -> bool:
    return (
        0 < n <= 64
        and mapping.dim() == 2
        and mapping.is_cuda
        and mapping.dtype in (torch.int32, torch.int64)
        and row_indices.dim() == 1
        and row_indices.shape[0] == n
        and row_indices.is_cuda
    )


def gather_at_host_positions(mapping, row_indices, positions, out=None):
    """``torch.where(pos >= 0, mapping[row_indices, pos.clamp(min=0)], 0)`` for a host
    list ``positions``, in one launch with the positions as kernel arguments.

    Writes into ``out`` when given (contiguous, ``mapping``'s dtype). Returns None when
    the shapes do not fit (the caller keeps its own path).
    """
    n = len(positions)
    if not host_position_gather_fits(mapping, row_indices, n):
        return None
    if out is None:
        out = torch.empty(n, dtype=mapping.dtype, device=mapping.device)
    elif (
        out.shape != (n,)
        or out.dtype != mapping.dtype
        or out.device != mapping.device
        or not out.is_contiguous()
    ):
        return None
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


@triton.jit
def _small_copy_with_host_ints_kernel(
    sources,
    destinations,
    sizes,
    cols,
    source_strides,
    dest_strides,
    int_destinations,
    int_encoded,
    gather_mapping,
    gather_strides,
    gather_rows,
    gather_outs,
    gather_encoded,
    BIT_WIDTHS: tl.constexpr,
    HAS_GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The fields of _small_copy_kernel, plus one field (program 0 of the last row of
    # the grid) for the work of _write_host_ints_kernel and, optionally, of
    # _gather_at_host_positions_kernel written into every tensor of gather_outs.
    field = tl.program_id(0)
    offsets = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    for i in tl.static_range(len(BIT_WIDTHS)):
        if field == i:
            _copy_small_field(
                sources[i],
                destinations[i],
                sizes[i],
                cols[i],
                source_strides[i][0],
                source_strides[i][1],
                dest_strides[i][0],
                dest_strides[i][1],
                offsets,
                BIT_WIDTHS[i],
            )
    if (field == len(BIT_WIDTHS)) & (tl.program_id(1) == 0):
        for i in tl.static_range(len(int_encoded)):
            for j in tl.static_range(len(int_encoded[i])):
                tl.store(int_destinations[i] + j, int_encoded[i][j] >> 4)
        if HAS_GATHER:
            stride0 = gather_strides[0] >> 4
            stride1 = gather_strides[1] >> 4
            for i in tl.static_range(len(gather_encoded)):
                pos = gather_encoded[i] >> 4
                row = tl.load(gather_rows + i).to(tl.int64)
                v = tl.load(
                    gather_mapping
                    + row * stride0
                    + tl.maximum(pos, 0).to(tl.int64) * stride1
                )
                v = tl.where(pos >= 0, v, tl.zeros_like(v))
                for k in tl.static_range(len(gather_outs)):
                    tl.store(gather_outs[k] + i, v)


def try_small_copy_with_host_ints(dsts, srcs, int_dsts, int_values, gather=None):
    """``try_small_copy(dsts, srcs)`` and ``write_host_ints(int_dsts, int_values)`` in
    one launch, plus, when ``gather = (mapping, row_indices, positions, outs)`` is
    given, ``gather_at_host_positions(mapping, row_indices, positions, out)`` for each
    ``out`` in ``outs``.

    Same bytes as the separate calls. Every tensor written (copy destinations, int
    destinations, gather outputs) must be disjoint from every other tensor the launch
    reads or writes, except a copy onto itself. Returns False, having launched nothing,
    when anything does not qualify; the caller then runs the separate calls.
    """
    if len(int_dsts) != len(int_values) or not int_dsts:
        return False
    plan = _plan_small_copy(dsts, srcs, min_fields=1)
    if plan is None:
        return False
    (sizes, cols, src_strides, dst_strides, bit_widths), copy_ranges = plan
    device = dsts[0].device
    written = []
    for dst, row in zip(int_dsts, int_values):
        if (
            dst.device != device
            or dst.dtype not in (torch.int32, torch.int64)
            or dst.ndim != 1
            or not dst.is_contiguous()
            or dst.numel() != len(row)
            or not len(row)
        ):
            return False
        written.append(_byte_range(dst))
    gather_args = (None,) * 5
    reads = []
    if gather is not None:
        mapping, row_indices, positions, outs = gather
        n = len(positions)
        if not outs or not host_position_gather_fits(mapping, row_indices, n):
            return False
        for out in outs:
            if (
                out.shape != (n,)
                or out.dtype != mapping.dtype
                or out.device != device
                or not out.is_contiguous()
            ):
                return False
            written.append(_byte_range(out))
        reads = [_byte_range(mapping), _byte_range(row_indices)]
        gather_args = (
            mapping,
            (16 * mapping.stride(0) + 3, 16 * mapping.stride(1) + 3),
            row_indices,
            tuple(outs),
            tuple(16 * int(p) + 3 for p in positions),
        )
    for i, w in enumerate(written):
        if any(_overlaps(w, r) for r in copy_ranges + reads + written[:i]):
            return False
    copy_dst_ranges = copy_ranges[len(srcs) :]
    if any(_overlaps(d, r) for d in copy_dst_ranges for r in reads):
        return False
    largest = max(sizes) >> 4
    _small_copy_with_host_ints_kernel[
        (len(dsts) + 1, max(1, triton.cdiv(largest, 256)))
    ](
        tuple(srcs),
        tuple(dsts),
        sizes,
        cols,
        src_strides,
        dst_strides,
        tuple(int_dsts),
        tuple(tuple(16 * int(v) + 3 for v in row) for row in int_values),
        *gather_args,
        BIT_WIDTHS=bit_widths,
        HAS_GATHER=gather is not None,
        BLOCK=256,
    )
    return True
