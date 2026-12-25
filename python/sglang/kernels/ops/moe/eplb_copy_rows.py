"""Gather or install every dense expert tensor in one GPU launch, preserving its storage order."""

import triton
import triton.language as tl

_BLOCK = 1024


def packed_row_width(tensors) -> int:
    """Return the int32 row width of the block-aligned packed buffer."""
    return sum(((t.shape[1] + _BLOCK - 1) // _BLOCK) * _BLOCK for t in tensors)


@triton.jit
def _move(
    X,
    packed,
    index,
    src,
    lengths: tl.constexpr,
    offsets: tl.constexpr,
    width: tl.constexpr,
    install: tl.constexpr,
    parts: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    slot = tl.load(index + row)
    pos = tl.program_id(0).to(tl.int64) * BLOCK
    local = tl.arange(0, BLOCK)
    # Each component starts on a BLOCK boundary. The scales can use MN-major storage.
    for i in tl.static_range(parts):
        if (pos >= offsets[i]) & (pos < offsets[i + 1]):
            rel = (pos - offsets[i]) + local
            mask = rel < lengths[i]
            tensor_ptr = X[i] + slot * lengths[i] + rel
            if install:
                packed_row = tl.load(src + row)
                val = tl.load(packed + packed_row * width + pos + local, mask=mask)
                tl.store(tensor_ptr, val, mask=mask)
            else:
                val = tl.load(tensor_ptr, mask=mask)
                tl.store(packed + row * width + pos + local, val, mask=mask)


def eplb_copy_rows(tensors, buf, slots, source, *, install):
    """Gather or install dense expert rows in a peer-ordered int32 buffer.

    The caller supplies CUDA storage-order int32 views with equal row counts.
    Each component occupies an integral number of 4 KiB blocks in ``buf`` and
    any non-multiple tail is masked cleanly. During install, ``source`` indexes
    the received rows and may repeat for replicas. Destination slots must be
    distinct. Empty ranks launch no work.
    """
    if slots.numel() == 0:
        return
    lengths = tuple(t.shape[1] for t in tensors)
    assert all(n > 0 for n in lengths)
    offsets_list = [0]
    for n in lengths:
        offsets_list.append(offsets_list[-1] + ((n + _BLOCK - 1) // _BLOCK) * _BLOCK)
    offsets = tuple(offsets_list)
    width = offsets[-1]
    assert buf.shape[1] == width
    _move[(width // _BLOCK, slots.numel())](
        tuple(tensors),
        buf,
        slots,
        source,
        lengths,
        offsets,
        width,
        install,
        len(lengths),
        _BLOCK,
        num_warps=4,
    )
