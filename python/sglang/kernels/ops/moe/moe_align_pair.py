"""Indexed MoE routing for two M tiles sharing the same local experts."""

import torch
import triton
import triton.language as tl


@triton.jit
def _histogram_and_pad(
    IDS,
    CURSOR32,
    DELTA16,
    SORTED32,
    TOTAL32,
    SORTED16,
    TOTAL16,
    NUM_ROUTES: tl.constexpr,
    EXPERTS: tl.constexpr,
    CAP32: tl.constexpr,
    CAP16: tl.constexpr,
    ROUTES: tl.constexpr,
    BINS: tl.constexpr,
    FILL: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:
        route = tl.arange(0, ROUTES)
        expert = tl.load(IDS + route, route < NUM_ROUTES, other=-1)
        bin_id = tl.where((expert >= 0) & (expert < EXPERTS), expert, EXPERTS)
        bins = tl.arange(0, BINS)
        counts = tl.where(bins < EXPERTS, tl.histogram(bin_id.to(tl.int32), BINS), 0)
        padded32 = tl.cdiv(counts, 32) * 32
        padded16 = tl.cdiv(counts, 16) * 16
        start32 = tl.cumsum(padded32, 0) - padded32
        start16 = tl.cumsum(padded16, 0) - padded16
        tl.store(CURSOR32 + bins, start32, bins < EXPERTS)
        tl.store(DELTA16 + bins, start16 - start32, bins < EXPERTS)
        tl.store(TOTAL32, tl.sum(padded32, 0))
        tl.store(TOTAL16, tl.sum(padded16, 0))
    else:
        row = (pid - 1) * FILL + tl.arange(0, FILL)
        tl.store(SORTED32 + row, NUM_ROUTES, row < CAP32)
        tl.store(SORTED16 + row, NUM_ROUTES, row < CAP16)


@triton.jit
def _scatter_pair(
    IDS,
    CURSOR32,
    DELTA16,
    SORTED32,
    EXPERT32,
    SORTED16,
    EXPERT16,
    NUM_ROUTES: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(IDS + route, route < NUM_ROUTES, other=-1)
    valid = (expert >= 0) & (expert < EXPERTS)
    # Both aligned runs have the same real routes before their trailing padding.
    # Reserve a single rank and translate it to the second run's base.
    row32 = tl.atomic_add(CURSOR32 + expert, 1, mask=valid, sem="relaxed")
    row16 = row32 + tl.load(DELTA16 + expert, valid, other=0)
    tl.store(SORTED32 + row32, route, valid)
    tl.store(SORTED16 + row16, route, valid)
    # Every live tile starts with a real route, including partial final tiles.
    tl.store(EXPERT32 + row32 // 32, expert, valid & (row32 % 32 == 0))
    tl.store(EXPERT16 + row16 // 16, expert, valid & (row16 % 16 == 0))


def moe_align_32_16(topk_ids: torch.Tensor, num_experts: int, w13: tuple, w2: tuple):
    """Write 32- and 16-row layouts for contiguous CUDA int32/int64 route IDs.

    Each output triple uses the single-tile alignment's int32 buffer capacities
    and NUM_ROUTES padding sentinel. Negative IDs are skipped. The decode
    launcher bounds the single-CTA histogram to 8192 routes and 1023 experts.
    """
    sorted32, expert32, total32 = w13
    sorted16, expert16, total16 = w2
    scratch = torch.empty((2, num_experts), device=topk_ids.device, dtype=torch.int32)
    cursor, delta = scratch.unbind()
    num_routes = topk_ids.numel()
    fill = 256
    _histogram_and_pad[(1 + triton.cdiv(sorted32.numel(), fill),)](
        topk_ids,
        cursor,
        delta,
        sorted32,
        total32,
        sorted16,
        total16,
        num_routes,
        num_experts,
        sorted32.numel(),
        sorted16.numel(),
        triton.next_power_of_2(num_routes),
        triton.next_power_of_2(num_experts + 1),
        fill,
    )
    _scatter_pair[(triton.cdiv(num_routes, 256),)](
        topk_ids,
        cursor,
        delta,
        sorted32,
        expert32,
        sorted16,
        expert16,
        num_routes,
        num_experts,
        256,
    )
