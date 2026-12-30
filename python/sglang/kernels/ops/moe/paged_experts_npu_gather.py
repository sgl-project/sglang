"""Mapped-host Triton page-in kernel for Ascend paged experts."""

import torch
import triton
import triton.language as tl

_MAX_GRID_BLOCKS = 65535


@triton.jit
def _gather_rows(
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
                    data = tl.load(host + expert * width + tl.minimum(words, width - 1))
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
        _gather_rows[(tiles, num_copies)](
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


# Each tile transfers 16 KiB of an aligned BF16 expert row as 32-bit words.
_PAGE_WORDS = 4096


def supports_overlap_row(row: torch.Tensor) -> bool:
    return 0 < row.nbytes < 2**31 and row.nbytes % (4 * _PAGE_WORDS) == 0


@triton.jit
def _paged_experts_copy_table(
    Hosts,
    Slots,
    Sizes,
    Count,
    BLOCK: tl.constexpr,
    FIRST: tl.constexpr,
):
    # All hits are encoded as one null descriptor with zero bytes.
    lane = tl.arange(0, BLOCK)
    n = tl.load(Count).to(tl.int32)
    for i in range(FIRST, n, 2):
        words = tl.load(Sizes + i).to(tl.int32) // 4
        if words > 0:
            src = tl.load(Hosts + i).to(tl.pointer_type(tl.int32))
            dst = tl.load(Slots + i).to(tl.pointer_type(tl.int32))
            for tile in range(tl.program_id(0), words // BLOCK, tl.num_programs(0)):
                idx = tile * BLOCK + lane
                values = tl.load(src + idx)
                tl.store(dst + idx, values)


def paged_experts_copy_table(descriptors, *, grid: int, table: int) -> None:
    # The device planner writes one descriptor per table in host insertion order.
    _paged_experts_copy_table[(grid,)](*descriptors, BLOCK=_PAGE_WORDS, FIRST=table)


@triton.jit
def _paged_experts_restore(
    Hot, Cold, HotMap, ColdMap, Resident, Out, H: tl.constexpr, BLOCK: tl.constexpr
):
    rank = tl.program_id(0) // tl.cdiv(H, BLOCK)
    cols = (tl.program_id(0) % tl.cdiv(H, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    if tl.load(Resident + rank) != 0:
        row = tl.abs(tl.load(HotMap + rank))
        values = tl.load(Hot + row * H + cols, mask=cols < H, other=0)
    else:
        row = tl.abs(tl.load(ColdMap + rank))
        values = tl.load(Cold + row * H + cols, mask=cols < H, other=0)
    tl.store(Out + rank * H + cols, values, mask=cols < H)


def paged_experts_restore(hot, cold, hot_map, cold_map, resident):
    out = torch.empty_like(cold)
    h = cold.shape[-1]
    block = min(4096, triton.next_power_of_2(h))
    _paged_experts_restore[(resident.numel() * triton.cdiv(h, block),)](
        hot, cold, hot_map, cold_map, resident, out, H=h, BLOCK=block
    )
    return out


@triton.jit
def _paged_experts_split(
    Ids,
    Slots,
    Before,
    Last,
    Step,
    Hot,
    Cold,
    Mask,
    T: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    idx = tl.arange(0, BT)
    col = tl.arange(0, BK)
    sel = tl.load(Slots + idx, mask=idx < T, other=0)
    prev = tl.load(Before + sel)
    ids = tl.load(Ids + idx, mask=idx < T, other=-1)
    # LRU stamps all hits and victims with the current step. T < K leaves
    # an unused slot for the other group's padding.
    age = tl.load(Last + col, mask=col < K, other=0)
    pad = tl.min(tl.where((col < K) & (age != tl.load(Step)), col, K), 0)
    hit = (prev == ids) & (ids >= 0)
    tl.store(Hot + idx, tl.where(hit, sel, pad), mask=idx < T)
    tl.store(Cold + idx, tl.where(hit, pad, sel), mask=idx < T)
    tl.store(Mask + idx, hit, mask=idx < T)


def paged_experts_split(routes, slots, before, last, step):
    t, k = routes.numel(), last.numel()
    hot = torch.empty_like(slots)
    cold = torch.empty_like(slots)
    mask = torch.empty_like(slots, dtype=torch.bool)
    _paged_experts_split[(1,)](
        routes,
        slots,
        before,
        last,
        step,
        hot,
        cold,
        mask,
        T=t,
        K=k,
        BT=triton.next_power_of_2(t),
        BK=triton.next_power_of_2(k),
    )
    return hot, cold, mask
