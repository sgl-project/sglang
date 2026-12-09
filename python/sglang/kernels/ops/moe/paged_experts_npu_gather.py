"""Mapped-host Triton page-in kernel for Ascend paged experts."""

import triton
import triton.language as tl


_MAX_GRID_BLOCKS = 65535


@triton.jit
def gather_rows(
    host_address,
    src,
    dst,
    count,
    slot_address,
    row_bytes,
    row_words: tl.constexpr,
    block_words: tl.constexpr,
    word_bytes: tl.constexpr,
):
    copy = tl.program_id(1)
    # A2 mapped loads can fault when a load mask is used in place of this branch.
    if copy < tl.load(count):
        width = row_words if row_words else tl.load(row_bytes) // word_bytes
        if width > 0:
            expert = tl.load(src + copy).to(tl.int64)
            slot = tl.load(dst + copy).to(tl.int64)
            word = tl.int32 if word_bytes == 4 else tl.int16
            host = tl.load(host_address).to(tl.pointer_type(word))
            slots = tl.load(slot_address).to(tl.pointer_type(word))
            lanes = tl.arange(0, block_words)
            num_tiles = tl.cdiv(width, block_words)
            for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
                words = tile * block_words + lanes
                if row_words and (row_words % block_words == 0):
                    data = tl.load(host + expert * width + words)
                    tl.store(slots + slot * width + words, data)
                else:
                    # Keep mapped host reads in bounds on the final partial tile.
                    data = tl.load(
                        host + expert * width + tl.minimum(words, width - 1)
                    )
                    tl.store(slots + slot * width + words, data, mask=words < width)


def triton_page_in(hosts, gpus, row_bytes, src, dst, count, layout=None):
    num_copies = src.numel()
    if not num_copies:
        return
    max_tiles = max(1, _MAX_GRID_BLOCKS // num_copies)
    for p in range(hosts.numel()):
        if layout is None:
            # No host-side readback or synchronization during graph capture.
            words, block, word_bytes, tiles = 0, 256, 2, min(32, max_tiles)
        else:
            words, word_bytes = layout[p]
            if words <= 0:
                continue
            block = min(4096, max(1, triton.next_power_of_2(words)))
            tiles = min((words + block - 1) // block, max_tiles)
        gather_rows[(tiles, num_copies)](
            hosts[p : p + 1],
            src,
            dst,
            count,
            gpus[p : p + 1],
            row_bytes[p : p + 1],
            words,
            block,
            word_bytes,
        )
