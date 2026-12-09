"""Device LRU policy and compact page-in plan on Ascend."""

import triton
import triton.language as tl


@triton.jit
def _apply_lru(
    Topk,
    Step,
    SlotExpert,
    ExpertSlot,
    SlotLastuse,
    Src,
    Dst,
    Count,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    slots = tl.arange(0, BLOCK_K)
    active = slots < K
    now = tl.load(Step) + 1

    # Pass 1: mark resident routed experts as used so Pass 2 will not evict them.
    for i in range(T):
        expert = tl.load(Topk + i)
        if (expert >= 0) & (expert < E):
            sl = tl.load(ExpertSlot + expert).to(tl.int32)
            if (sl >= 0) & (sl < K):
                tl.store(SlotLastuse + sl, now)

    # Pass 2: evict LRU slot on misses using direct memory loads/stores to avoid
    # loop-carried vector SSA values (which Triton-Ascend lowers into scf.if and
    # rejects in BlockPtrAnalysis when computing ExpertSlot + old).
    int64_max = 9223372036854775807
    misses = 0
    for i in range(T):
        expert = tl.load(Topk + i)
        if (expert >= 0) & (expert < E):
            sl = tl.load(ExpertSlot + expert).to(tl.int32)
            if sl < 0:
                ages = tl.load(SlotLastuse + slots, mask=active, other=0)
                avail = active & (ages != now)
                score = tl.where(
                    avail,
                    (ages.to(tl.int64) << 16) | slots.to(tl.int64),
                    int64_max,
                )
                victim = (tl.min(score, 0) & 0xFFFF).to(tl.int32)
                old = tl.load(SlotExpert + victim).to(tl.int32)
                if (old >= 0) & (old < E):
                    tl.store(ExpertSlot + old, -1)
                tl.store(SlotExpert + victim, expert)
                tl.store(ExpertSlot + expert, victim)
                tl.store(SlotLastuse + victim, now)
                tl.store(Src + misses, expert)
                tl.store(Dst + misses, victim)
                misses += 1
    tl.store(Step, now)
    tl.store(Count, misses)
    return misses


@triton.jit
def decide_kernel(
    Topk,
    Weights,
    Step,
    SlotExpert,
    ExpertSlot,
    SlotLastuse,
    Src,
    Dst,
    Count,
    RunIds,
    RunW,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    _apply_lru(
        Topk,
        Step,
        SlotExpert,
        ExpertSlot,
        SlotLastuse,
        Src,
        Dst,
        Count,
        T,
        E,
        K,
        BLOCK_K,
    )
    routes = tl.arange(0, BLOCK_T)
    ids = tl.load(Topk + routes, mask=routes < T, other=-1).to(tl.int32)
    valid = (ids >= 0) & (ids < E)
    mapped = tl.load(ExpertSlot + tl.where(valid, ids, 0), mask=valid, other=-1)
    active = valid & (mapped >= 0)
    weights = tl.load(Weights + routes, mask=routes < T, other=0.0)
    tl.store(RunIds + routes, tl.where(active, mapped, 0), mask=routes < T)
    tl.store(RunW + routes, tl.where(active, weights, 0.0), mask=routes < T)


@triton.jit
def _write_gather_descriptors(
    Hosts,
    Gpus,
    RowBytes,
    Src,
    Dst,
    n,
    OutSrcs,
    OutDsts,
    OutLens,
    OutCount,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    ADDRESS_TABLES: tl.constexpr,
):
    if n == 0:
        tl.store(OutCount, 1)
        # MemFabric expects one zero-length descriptor when every route hits.
        if ADDRESS_TABLES:
            # ExpertPool probes this null-address no-op before enabling sparse_copy.
            tl.store(OutSrcs, 0)
            tl.store(OutDsts, 0)
        else:
            tl.store(OutSrcs, tl.load(Hosts))
            tl.store(OutDsts, tl.load(Gpus))
        tl.store(OutLens, 0)
    else:
        tl.store(OutCount, (n * P).to(tl.uint32))
        table = tl.arange(0, BLOCK_P)
        valid = table < P
        sizes = tl.load(RowBytes + table, mask=valid, other=0)
        if not ADDRESS_TABLES:
            host_bases = tl.load(Hosts + table, mask=valid, other=0)
            slot_bases = tl.load(Gpus + table, mask=valid, other=0)
        for i in range(n):
            expert = tl.load(Src + i).to(tl.int64)
            slot = tl.load(Dst + i).to(tl.int64)
            if ADDRESS_TABLES:
                source = tl.load(Hosts + expert * P + table, mask=valid, other=0)
                destination = tl.load(Gpus + slot * P + table, mask=valid, other=0)
            else:
                source = host_bases + expert * sizes
                destination = slot_bases + slot * sizes
            entry = i * P + table
            tl.store(OutSrcs + entry, source, mask=valid)
            tl.store(OutDsts + entry, destination, mask=valid)
            tl.store(OutLens + entry, sizes.to(tl.uint32), mask=valid)


@triton.jit
def _prepare_gather_descriptors_kernel(
    Hosts,
    Gpus,
    RowBytes,
    Src,
    Dst,
    Count,
    OutSrcs,
    OutDsts,
    OutLens,
    OutCount,
    P: tl.constexpr,
    K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    ADDRESS_TABLES: tl.constexpr = False,
):
    n = tl.minimum(K, tl.load(Count).to(tl.int32))
    _write_gather_descriptors(
        Hosts,
        Gpus,
        RowBytes,
        Src,
        Dst,
        n,
        OutSrcs,
        OutDsts,
        OutLens,
        OutCount,
        P,
        BLOCK_P,
        ADDRESS_TABLES,
    )


@triton.jit
def decide_and_prepare_kernel(
    Topk,
    Weights,
    Step,
    SlotExpert,
    ExpertSlot,
    SlotLastuse,
    Src,
    Dst,
    Count,
    RunIds,
    RunW,
    Hosts,
    Gpus,
    RowBytes,
    OutSrcs,
    OutDsts,
    OutLens,
    OutCount,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ADDRESS_TABLES: tl.constexpr = False,
):
    misses = _apply_lru(
        Topk,
        Step,
        SlotExpert,
        ExpertSlot,
        SlotLastuse,
        Src,
        Dst,
        Count,
        T,
        E,
        K,
        BLOCK_K,
    )
    routes = tl.arange(0, BLOCK_T)
    ids = tl.load(Topk + routes, mask=routes < T, other=-1).to(tl.int32)
    valid = (ids >= 0) & (ids < E)
    mapped = tl.load(ExpertSlot + tl.where(valid, ids, 0), mask=valid, other=-1)
    active = valid & (mapped >= 0)
    weights = tl.load(Weights + routes, mask=routes < T, other=0.0)
    tl.store(RunIds + routes, tl.where(active, mapped, 0), mask=routes < T)
    tl.store(RunW + routes, tl.where(active, weights, 0.0), mask=routes < T)

    _write_gather_descriptors(
        Hosts,
        Gpus,
        RowBytes,
        Src,
        Dst,
        tl.minimum(K, misses),
        OutSrcs,
        OutDsts,
        OutLens,
        OutCount,
        P,
        BLOCK_P,
        ADDRESS_TABLES,
    )
