import torch
import triton
import triton.language as tl


@triton.jit
def _small_copy_kernel(
    sources,
    destinations,
    sizes,
    cols,
    source_strides,
    dest_strides,
    SRC_BITS: tl.constexpr,
    DST_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Every int, addresses included, arrives as 16 * v + 3 (try_small_copy).
    field = tl.program_id(0)
    offsets = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    for i in tl.static_range(len(SRC_BITS)):
        if field == i:
            c = cols[i] >> 4
            src_offset = offsets // c * (source_strides[i][0] >> 4) + offsets % c * (
                source_strides[i][1] >> 4
            )
            dst_offset = offsets // c * (dest_strides[i][0] >> 4) + offsets % c * (
                dest_strides[i][1] >> 4
            )
            mask = offsets < (sizes[i] >> 4)
            src = sources[i] >> 4
            dst = destinations[i] >> 4
            if SRC_BITS[i] == DST_BITS[i]:  # same dtype: the raw bits
                if SRC_BITS[i] == 8:
                    src = src.to(tl.pointer_type(tl.uint8))
                    dst = dst.to(tl.pointer_type(tl.uint8))
                elif SRC_BITS[i] == 16:
                    src = src.to(tl.pointer_type(tl.uint16))
                    dst = dst.to(tl.pointer_type(tl.uint16))
                elif SRC_BITS[i] == 32:
                    src = src.to(tl.pointer_type(tl.uint32))
                    dst = dst.to(tl.pointer_type(tl.uint32))
                else:
                    src = src.to(tl.pointer_type(tl.uint64))
                    dst = dst.to(tl.pointer_type(tl.uint64))
                values = tl.load(src + src_offset, mask, other=0)
                tl.store(dst + dst_offset, values, mask)
            else:  # int32 <-> int64, as a cast converts
                if SRC_BITS[i] == 32:
                    src = src.to(tl.pointer_type(tl.int32))
                    dst = dst.to(tl.pointer_type(tl.int64))
                    values = tl.load(src + src_offset, mask, other=0)
                    tl.store(dst + dst_offset, values.to(tl.int64), mask)
                else:
                    src = src.to(tl.pointer_type(tl.int64))
                    dst = dst.to(tl.pointer_type(tl.int32))
                    values = tl.load(src + src_offset, mask, other=0)
                    tl.store(dst + dst_offset, values.to(tl.int32), mask)


def _encode(v: int) -> int:
    """16 * v + 3: odd and never 1, so Triton, which keys a build on every int in a
    tuple argument (equal to 1, divisible by 16) even under do_not_specialize, keys
    none of these values. Addresses go the same way, so a view's alignment never
    selects another build either."""
    return 16 * int(v) + 3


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
    sizes, cols, src_strides, dst_strides, src_bits, dst_bits = [], [], [], [], [], []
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
        sizes.append(n)
        cols.append(c)
        src_strides.append(ss)
        dst_strides.append(ds)
        src_bits.append(src.element_size() * 8)
        dst_bits.append(dst.element_size() * 8)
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
    largest = max(sizes)
    if largest:
        _small_copy_kernel[(len(dsts), triton.cdiv(largest, 256))](
            tuple(_encode(t.data_ptr()) for t in srcs),
            tuple(_encode(t.data_ptr()) for t in dsts),
            tuple(_encode(v) for v in sizes),
            tuple(_encode(v) for v in cols),
            tuple(tuple(_encode(v) for v in st) for st in src_strides),
            tuple(tuple(_encode(v) for v in st) for st in dst_strides),
            tuple(src_bits),
            tuple(dst_bits),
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
