"""Gather or install every dense expert tensor in one GPU launch, preserving its storage order."""

import triton
import triton.language as tl


@triton.jit
def _move(
    X,
    packed,
    index,
    src,
    lengths: tl.constexpr,
    width: tl.constexpr,
    install: tl.constexpr,
    parts: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    slot = tl.load(index + row)
    pos = tl.program_id(0) * BLOCK
    local = tl.arange(0, BLOCK)
    offset = 0
    # Each tensor has a whole number of blocks. The scales can use MN-major storage.
    for i in tl.static_range(parts):
        if (pos >= offset) & (pos < offset + lengths[i]):
            tensor_ptr = X[i] + slot * lengths[i] + (pos - offset) + local
            if install:
                packed_row = tl.load(src + row)
                tl.store(tensor_ptr, tl.load(packed + packed_row * width + pos + local))
            else:
                tl.store(packed + row * width + pos + local, tl.load(tensor_ptr))
        offset += lengths[i]


def eplb_copy_rows(tensors, buf, slots, source, *, install):
    """Gather or install dense expert rows in a peer-ordered int32 buffer.

    The caller supplies CUDA storage-order views with equal row counts.
    Each component occupies an integral number of 4 KiB blocks. During
    install, source indexes the received rows and may repeat for replicas.
    Destination slots must be distinct. Empty ranks launch no work.
    """
    if slots.numel() == 0:
        return
    lengths = tuple(t.shape[1] for t in tensors)
    assert all(n % 1024 == 0 for n in lengths)
    width = sum(lengths)
    _move[(width // 1024, slots.numel())](
        tuple(tensors),
        buf,
        slots,
        source,
        lengths,
        width,
        install,
        len(lengths),
        1024,
        num_warps=4,
    )
