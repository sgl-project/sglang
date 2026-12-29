"""Mapped-host Triton page-in kernel for Ascend paged experts.

Uses a persistent fixed-grid launch (bounded by ``blocks``) instead of launching
``(tiles, K)`` blocks so cache-hit steps (``count == 0``) exit in a handful of AIV
programs rather than dispatching tens of thousands of no-op blocks, while preserving
unmasked constexpr-aligned DMA burst transfers and narrow-grid side-stream pre-copy.
"""

import triton
import triton.language as tl

_DEFAULT_PERSISTENT_BLOCKS = 48
_MAX_GRID_BLOCKS = 65535


@triton.jit
def _gather_rows_persistent(
    host_address,
    src,
    dst,
    count,
    slot_address,
    row_bytes,
    max_copies: tl.constexpr,
    row_words: tl.constexpr,
    block_words: tl.constexpr,
    word_bytes: tl.constexpr,
):
    n = tl.minimum(max_copies, tl.load(count).to(tl.int32))
    if n <= 0:
        return
    width = row_words if row_words else (tl.load(row_bytes) // word_bytes)
    if width <= 0:
        return

    word = tl.int32 if word_bytes == 4 else tl.int16
    host = tl.load(host_address).to(tl.pointer_type(word))
    slots = tl.load(slot_address).to(tl.pointer_type(word))
    lanes = tl.arange(0, block_words)
    num_tiles = tl.cdiv(width, block_words)
    total_tiles = n * num_tiles
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for linear_idx in range(pid, total_tiles, num_progs):
        copy = linear_idx // num_tiles
        tile = linear_idx - copy * num_tiles
        expert = tl.load(src + copy).to(tl.int64)
        slot = tl.load(dst + copy).to(tl.int64)
        words = tile * block_words + lanes
        if row_words and (row_words % block_words == 0):
            data = tl.load(host + expert * width + words)
            tl.store(slots + slot * width + words, data)
        else:
            # Keep mapped host reads in bounds on the final partial tile.
            data = tl.load(host + expert * width + tl.minimum(words, width - 1))
            tl.store(slots + slot * width + words, data, mask=words < width)


def triton_page_in(
    hosts,
    gpus,
    row_bytes,
    src,
    dst,
    count,
    layout=None,
    blocks: int = _DEFAULT_PERSISTENT_BLOCKS,
):
    num_copies = src.numel()
    if not num_copies:
        return
    grid_cap = max(1, min(int(blocks), _MAX_GRID_BLOCKS))
    for p in range(hosts.numel()):
        if layout is None:
            # No host-side readback or synchronization during graph capture.
            words, block, word_bytes = 0, 256, 2
            grid = min(grid_cap, 32)
        else:
            words, word_bytes = layout[p]
            if words <= 0:
                continue
            block = min(4096, max(1, triton.next_power_of_2(words)))
            tiles_per_copy = (words + block - 1) // block
            grid = min(grid_cap, max(1, tiles_per_copy * num_copies))
        _gather_rows_persistent[(grid,)](
            hosts[p : p + 1],
            src,
            dst,
            count,
            gpus[p : p + 1],
            row_bytes[p : p + 1],
            num_copies,
            words,
            block,
            word_bytes,
        )
