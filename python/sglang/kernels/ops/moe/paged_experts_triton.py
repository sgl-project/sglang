"""Triton implementations of the paged-experts residency kernels, for devices without the JIT CUDA
build (Intel XPU). Same contract as ``moe/paged_experts.cuh``, plan for plan; ``paged_experts.py``
dispatches XPU tensors here, so the module also carries the rest of that backend contract: the
pinned host pointer, and errors for the disk tier's kernels and the fused host copy.

Each kernel is one program over the layer's residency state except the gather. The decide runs in
phases separated by work-group barriers instead of the CUDA kernel's serial eviction loop: the
victims are the candidate slots in (last use, slot) order and the page-ins the distinct missing
experts in entry order, so the k-th page-in takes the k-th victim, which is the plan the serial
loop makes. ``tl.debug_barrier`` fences global memory on XPU (OpenCL ``barrier(3)``) and on CUDA
(``bar.sync``), so a phase reads what the one before wrote.
"""

from __future__ import annotations

from functools import partial

import torch
import triton
import triton.language as tl

_INT_MAX = tl.constexpr(2**31 - 1)
# Below every slot index (>= 0) and the -1 of a missing expert, for T < 2**30 entries.
_MARK = tl.constexpr(1 << 30)
# Last uses a victim key holds exactly: 21 bits beside the 10 of the slot (K <= 1024), in int32
# because int64 keys sort 10-20x slower on a B60 (tl.sort, Triton 3.7).
_SPAN = tl.constexpr((1 << 21) - 1)


@triton.jit
def _decide_kernel(
    topk,
    weights,
    T,
    E,
    K,
    step,
    slot_expert,
    expert_slot,
    slot_lastuse,
    src,
    dst,
    count,
    run_ids,
    run_w,
    KB: tl.constexpr,
    TB: tl.constexpr,
):
    t = tl.arange(0, TB)
    tmask = t < T
    e_t = tl.load(topk + t, mask=tmask, other=-1)
    valid = tmask & (e_t >= 0) & (e_t < E)
    s_t = tl.load(expert_slot + e_t, mask=valid, other=-1)
    now = tl.load(step) + 1
    missing = valid & (s_t < 0)
    # Stamp the slots of the resident experts the step uses; mark each missing expert with its
    # first entry (its expert_slot is rewritten below, as every missing expert is paged in).
    tl.store(slot_lastuse + s_t, tl.zeros_like(s_t) + now, mask=valid & (s_t >= 0))
    tl.atomic_min(expert_slot + e_t, t - _MARK, mask=missing)
    tl.debug_barrier()

    mark = tl.load(expert_slot + e_t, mask=missing, other=0)
    first = missing & (mark == t - _MARK)
    n = tl.sum(first.to(tl.int32), axis=0)
    if n > 0:  # most decode steps page nothing
        # The page-ins: the first entries of the missing experts, in entry order.
        entry = tl.sort(tl.where(first, t, TB))
        tl.store(src + t, tl.load(topk + entry, mask=t < n, other=0), mask=t < n)
        # The victims: the n candidate slots first in (last use, slot) order.
        k = tl.arange(0, KB)
        lastuse = tl.load(slot_lastuse + k, mask=k < K, other=0)
        cand = (k < K) & (lastuse != now)
        lo = tl.min(tl.where(cand, lastuse, _INT_MAX), axis=0)
        hi = tl.max(tl.where(cand, lastuse, 0), axis=0)
        if hi - lo < _SPAN:
            key = tl.where(cand, ((lastuse - lo) << 10) | k, _INT_MAX)
            victim_slot = tl.sort(key) & 1023
        else:  # last uses millions of steps apart: n picks of the oldest
            victim_slot = tl.zeros([KB], dtype=tl.int32)
            left = cand
            for j in range(n):
                oldest = tl.min(tl.where(left, lastuse, _INT_MAX), axis=0)
                pick = tl.min(tl.where(left & (lastuse == oldest), k, KB), axis=0)
                victim_slot = tl.where(k == j, pick, victim_slot)
                left = left & (k != pick)
        planned = k < n
        old = tl.load(slot_expert + victim_slot, mask=planned, other=-1)
        tl.debug_barrier()
        tl.store(dst + k, victim_slot, mask=planned)
        tl.store(slot_lastuse + victim_slot, tl.zeros_like(k) + now, mask=planned)
        tl.store(
            expert_slot + old, tl.full([KB], -1, tl.int32), mask=planned & (old >= 0)
        )
        tl.debug_barrier()
        # The page-ins take their slots (no evicted expert is paged in).
        paged = tl.load(src + k, mask=planned, other=0)
        tl.store(slot_expert + victim_slot, paged, mask=planned)
        tl.store(expert_slot + paged, victim_slot, mask=planned)
    tl.store(count, n)
    tl.store(step, now)
    tl.debug_barrier()

    # The runner inputs; padding gets slot 0 and weight 0.
    slot = tl.load(expert_slot + e_t, mask=valid, other=-1)
    w = tl.load(weights + t, mask=tmask, other=0.0)
    tl.store(run_ids + t, tl.where(slot >= 0, slot, 0), mask=tmask)
    tl.store(run_w + t, tl.where(slot >= 0, w, 0.0), mask=tmask)


def paged_experts_decide(
    topk: torch.Tensor,
    topk_weights: torch.Tensor,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    run_ids: torch.Tensor,
    run_w: torch.Tensor,
    host_ids: int = 0,
) -> None:
    """Up to 1024 slots and K routed entries (int32 ids, fp32 weights), as the CUDA kernel."""
    if host_ids:
        raise NotImplementedError(
            "paged_experts_decide with host_ids (fused host copy) is not implemented for 'xpu'"
        )
    num_entries, num_slots = topk.numel(), slot_expert.numel()
    if num_entries > num_slots:
        raise ValueError(
            f"paged_experts_decide needs at most K={num_slots} routed entries, got "
            f"{num_entries}"
        )
    if num_slots > 1024:
        raise ValueError(f"paged_experts_decide: at most 1024 slots, got {num_slots}")
    # Arbitrary floor of 32 lanes; warps measured on a B60: 4 best up to 256 slots, 16 above.
    kb = max(triton.next_power_of_2(num_slots), 32)
    tb = max(triton.next_power_of_2(max(num_entries, 1)), 32)
    _decide_kernel[(1,)](
        topk,
        topk_weights,
        num_entries,
        expert_slot.numel(),
        num_slots,
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        src,
        dst,
        count,
        run_ids,
        run_w,
        KB=kb,
        TB=tb,
        num_warps=4 if kb <= 256 else 16,
    )


@triton.jit
def _copy_rows(host, gpu, row, src, dst, n, pid, nprog, BLOCK: tl.constexpr):
    """Rows ``src[i]`` of ``host`` into rows ``dst[i]`` of ``gpu`` for ``i < n``, ``row``
    elements each, split into units of ``BLOCK`` elements over the grid."""
    chunks = tl.cdiv(row, BLOCK)
    offs = tl.arange(0, BLOCK)
    for u in range(pid, n * chunks, nprog):
        i = u // chunks
        col = (u % chunks) * BLOCK + offs
        mask = col < row
        s = tl.load(src + i).to(tl.int64)
        d = tl.load(dst + i).to(tl.int64)
        v = tl.load(host + s * row + col, mask=mask)
        tl.store(gpu + d * row + col, v, mask=mask)


@triton.jit
def _gather_kernel(hosts, gpus, row_bytes, P, src, dst, count, BLOCK: tl.constexpr):
    n = tl.load(count)
    if n > 0:  # most decode steps page nothing
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        for p in range(P):
            host_addr = tl.load(hosts + p)
            gpu_addr = tl.load(gpus + p)
            nbytes = tl.load(row_bytes + p)
            # Each row in the widest unit its size allows, as the CUDA kernel: 8 bytes read the
            # host link at 24 GB/s on a B60, 4 bytes at 20 (16 bytes: no faster than 8).
            if nbytes % 8 == 0:
                _copy_rows(
                    host_addr.to(tl.pointer_type(tl.int64)),
                    gpu_addr.to(tl.pointer_type(tl.int64)),
                    nbytes // 8,
                    src,
                    dst,
                    n,
                    pid,
                    nprog,
                    BLOCK,
                )
            elif nbytes % 4 == 0:
                _copy_rows(
                    host_addr.to(tl.pointer_type(tl.int32)),
                    gpu_addr.to(tl.pointer_type(tl.int32)),
                    nbytes // 4,
                    src,
                    dst,
                    n,
                    pid,
                    nprog,
                    BLOCK,
                )
            else:
                _copy_rows(
                    host_addr.to(tl.pointer_type(tl.int16)),
                    gpu_addr.to(tl.pointer_type(tl.int16)),
                    nbytes // 2,
                    src,
                    dst,
                    n,
                    pid,
                    nprog,
                    BLOCK,
                )


def paged_experts_gather(
    hosts: torch.Tensor,
    gpus: torch.Tensor,
    row_bytes: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    blocks: int = 256,
) -> None:
    if not 1 <= blocks <= 4096:
        raise ValueError(f"paged_experts_gather: blocks out of range: {blocks}")
    # 1024 units per step; block size, warps and grid (16 to 1024) measured alike on a B60.
    _gather_kernel[(blocks,)](
        hosts, gpus, row_bytes, hosts.numel(), src, dst, count, BLOCK=1024, num_warps=4
    )


@triton.jit
def _precopy_plan_kernel(
    logits,
    top_k,
    margin,
    max_copies,
    E,
    K,
    step,
    slot_expert,
    expert_slot,
    slot_lastuse,
    src,
    dst,
    count,
    last,
    last_stamp,
    counts,
    EB: tl.constexpr,
    KB: tl.constexpr,
    RB: tl.constexpr,
):
    now = tl.load(step)
    then = tl.load(last_stamp)
    k = tl.arange(0, KB)
    kmask = k < K
    lastuse = tl.load(slot_lastuse + k, mask=kmask, other=_INT_MAX)
    held = tl.load(slot_expert + k, mask=kmask, other=-1)
    # The previous plan: a copied expert is used if its slot was stamped after the copy.
    prev = tl.load(last + k, mask=kmask, other=-1)
    copied = kmask & (prev >= 0)
    prev_slot = tl.load(expert_slot + prev, mask=copied & (prev < E), other=-1)
    prev_use = tl.load(slot_lastuse + prev_slot, mask=prev_slot >= 0, other=0)
    used = tl.sum((copied & (prev_slot >= 0) & (prev_use > then)).to(tl.int32), axis=0)
    wasted = tl.sum(copied.to(tl.int32), axis=0) - used

    # The top_k + 1 best logits, ties to the lower id (the router's top-k selection).
    ei = tl.arange(0, EB)
    x = tl.load(logits + ei, mask=ei < E, other=float("-inf")).to(tl.float32)
    v = x
    r = tl.arange(0, RB)
    best_val = tl.full([RB], float("-inf"), tl.float32)
    best_idx = tl.full([RB], -1, tl.int32)
    for j in range(top_k + 1):
        bv = tl.max(v, axis=0)
        bi = tl.min(tl.where(v == bv, ei, _INT_MAX), axis=0)
        best_val = tl.where(r == j, bv, best_val)
        best_idx = tl.where(r == j, bi, best_idx)
        v = tl.where(ei == bi, float("-inf"), v)
    top = tl.max(best_val, axis=0)
    cut = tl.sum(tl.where(r == top_k, best_val, 0.0), axis=0)
    denom = tl.sum(tl.where(ei < E, tl.exp(x - top), 0.0), axis=0)
    pred_margin = (tl.exp(best_val - top) - tl.exp(cut - top)) / denom
    predicted = (r < top_k) & (best_idx >= 0) & (best_idx < E)
    pred_slot = tl.load(expert_slot + best_idx, mask=predicted, other=-1)
    # A slot holding a predicted expert is never a victim.
    keep = (
        tl.sum(
            ((pred_slot[None, :] == k[:, None]) & predicted[None, :]).to(tl.int32),
            axis=1,
        )
        > 0
    )

    # Best first: each predicted expert above the margin and in no slot takes the least
    # recently used slot outside the prediction, until max_copies or no slot is left.
    n = 0
    skipped = 0
    running = max_copies > 0
    plan_src = tl.full([KB], -1, tl.int32)
    plan_dst = tl.zeros([KB], dtype=tl.int32)
    for j in range(top_k):
        e = tl.sum(tl.where(r == j, best_idx, 0), axis=0)
        mj = tl.sum(tl.where(r == j, pred_margin, 0.0), axis=0)
        sj = tl.sum(tl.where(r == j, pred_slot, 0), axis=0)
        in_range = (e >= 0) & (e < E)
        skip = running & in_range & ((mj <= margin) | (mj != mj) | (sj >= 0))
        want = running & in_range & ~skip
        key = tl.where(kmask & ~keep, lastuse, _INT_MAX)
        oldest = tl.min(key, axis=0)
        pick = tl.min(tl.where(key == oldest, k, KB), axis=0)
        found = oldest < _INT_MAX
        go = want & found
        evicted = tl.sum(tl.where(k == pick, held, 0), axis=0)
        tl.store(expert_slot + evicted, -1, mask=go & (evicted >= 0))
        tl.store(expert_slot + e, pick, mask=go)
        here = (k == pick) & go
        held = tl.where(here, e, held)
        lastuse = tl.where(here, now, lastuse)
        keep = keep | here
        plan_src = tl.where((k == n) & go, e, plan_src)
        plan_dst = tl.where((k == n) & go, pick, plan_dst)
        skipped += skip.to(tl.int32)
        n += go.to(tl.int32)
        running = running & ~(want & ~found) & (n < max_copies)

    tl.store(slot_expert + k, held, mask=kmask)
    tl.store(slot_lastuse + k, lastuse, mask=kmask)
    tl.store(src + k, plan_src, mask=k < n)
    tl.store(dst + k, plan_dst, mask=k < n)
    tl.store(last + k, tl.where(k < n, plan_src, -1), mask=kmask)
    tl.store(count, n)
    tl.store(last_stamp, now)
    tl.store(counts, tl.load(counts) + n)
    tl.store(counts + 1, tl.load(counts + 1) + used)
    tl.store(counts + 2, tl.load(counts + 2) + wasted)
    tl.store(counts + 3, tl.load(counts + 3) + skipped)


def paged_experts_precopy_plan(
    logits: torch.Tensor,
    top_k: int,
    margin: float,
    max_copies: int,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    last: torch.Tensor,
    last_stamp: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    num_experts, num_slots = logits.numel(), slot_expert.numel()
    if not 1 <= num_experts <= 1024:
        raise ValueError(
            f"paged experts pre-copy: at most 1024 experts, got {num_experts}"
        )
    if not 1 <= top_k <= min(32, num_experts - 1):
        raise ValueError(f"paged experts pre-copy: top_k out of range: {top_k}")
    if not 0 <= max_copies <= num_slots:
        raise ValueError(
            f"paged experts pre-copy: max_copies out of range: {max_copies}"
        )
    if num_slots > 1024:
        raise ValueError(f"paged experts pre-copy: at most 1024 slots, got {num_slots}")
    if counts.numel() != 4:
        raise ValueError("paged experts pre-copy: counts holds 4 counters")
    _precopy_plan_kernel[(1,)](
        logits,
        top_k,
        float(margin),
        max_copies,
        num_experts,
        num_slots,
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        src,
        dst,
        count,
        last,
        last_stamp,
        counts,
        EB=triton.next_power_of_2(num_experts),
        KB=triton.next_power_of_2(num_slots),
        RB=triton.next_power_of_2(top_k + 1),
        num_warps=4,
    )


def paged_experts_host_device_pointer(pinned: torch.Tensor) -> int:
    """torch's pinned memory on XPU is a USM host allocation, which the device reads at its host
    address."""
    if not pinned.is_pinned():
        raise ValueError("paged_experts_host_device_pointer needs pinned memory")
    return pinned.data_ptr()


def _not_implemented(op_name: str, /, *args, **kwargs) -> None:
    raise NotImplementedError(f"{op_name} is not implemented for 'xpu'")


# The disk tier is refused on XPU.
paged_experts_rows_to_slots = partial(_not_implemented, "paged_experts_rows_to_slots")
paged_experts_tiered_plan = partial(_not_implemented, "paged_experts_tiered_plan")
paged_experts_await_rows = partial(_not_implemented, "paged_experts_await_rows")
