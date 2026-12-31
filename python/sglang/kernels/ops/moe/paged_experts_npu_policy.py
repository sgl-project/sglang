"""Device LRU / TinyLFU policy, precopy planner, and compact page-in plan on Ascend."""

import triton
import triton.language as tl


@triton.jit
def _apply_lru(
    Topk,
    Step,
    SlotExpert,
    ExpertSlot,
    SlotLastuse,
    SlotFreq,
    Stats,
    Src,
    Dst,
    Count,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_FREQ: tl.constexpr,
    TRACK_STATS: tl.constexpr,
):
    slots = tl.arange(0, BLOCK_K)
    active = slots < K
    now = tl.load(Step) + 1

    # Periodic frequency aging (halve every 128 steps) so stale hot experts age out smoothly.
    if USE_FREQ:
        if (now & 127) == 0:
            cur_f = tl.load(SlotFreq + slots, mask=active, other=0)
            tl.store(SlotFreq + slots, cur_f >> 1, mask=active)

    # Pass 1: mark resident routed experts as used so Pass 2 will not evict them.
    routed = 0
    hits = 0
    for i in range(T):
        expert = tl.load(Topk + i)
        if (expert >= 0) & (expert < E):
            routed += 1
            sl = tl.load(ExpertSlot + expert).to(tl.int32)
            if (sl >= 0) & (sl < K):
                tl.store(SlotLastuse + sl, now)
                hits += 1
                if USE_FREQ:
                    f = tl.load(SlotFreq + sl)
                    tl.store(SlotFreq + sl, tl.minimum(15, f + 1))

    # Pass 2: evict LRU (or TinyLFU frequency-protected LRU) slot on misses using direct
    # memory loads/stores to avoid loop-carried vector SSA values (which Triton-Ascend
    # lowers into scf.if and rejects in BlockPtrAnalysis).
    int64_max = 9223372036854775807
    misses = 0
    for i in range(T):
        expert = tl.load(Topk + i)
        if (expert >= 0) & (expert < E):
            sl = tl.load(ExpertSlot + expert).to(tl.int32)
            if sl < 0:
                ages = tl.load(SlotLastuse + slots, mask=active, other=0)
                avail = active & (ages != now)
                if USE_FREQ:
                    freqs = tl.load(SlotFreq + slots, mask=active, other=0)
                    eff_age = ages.to(tl.int64) + (freqs.to(tl.int64) * 16)
                else:
                    eff_age = ages.to(tl.int64)
                score = tl.where(
                    avail,
                    (eff_age << 16) | slots.to(tl.int64),
                    int64_max,
                )
                victim = (tl.min(score, 0) & 0xFFFF).to(tl.int32)
                old = tl.load(SlotExpert + victim).to(tl.int32)
                if (old >= 0) & (old < E):
                    tl.store(ExpertSlot + old, -1)
                tl.store(SlotExpert + victim, expert)
                tl.store(ExpertSlot + expert, victim)
                tl.store(SlotLastuse + victim, now)
                if USE_FREQ:
                    tl.store(SlotFreq + victim, 1)
                tl.store(Src + misses, expert)
                tl.store(Dst + misses, victim)
                misses += 1
    tl.store(Step, now)
    tl.store(Count, misses)
    if TRACK_STATS:
        tl.store(Stats + 0, tl.load(Stats + 0) + routed.to(tl.int64))
        tl.store(Stats + 1, tl.load(Stats + 1) + hits.to(tl.int64))
        tl.store(Stats + 2, tl.load(Stats + 2) + misses.to(tl.int64))
        tl.store(Stats + 3, tl.load(Stats + 3) + 1)
    return misses


@triton.jit
def _remap_routes(
    Topk,
    Weights,
    ExpertSlot,
    RunIds,
    RunW,
    T: tl.constexpr,
    E: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    routes = tl.arange(0, BLOCK_T)
    ids = tl.load(Topk + routes, mask=routes < T, other=-1).to(tl.int32)
    valid = (ids >= 0) & (ids < E)
    mapped = tl.load(ExpertSlot + tl.where(valid, ids, 0), mask=valid, other=-1)
    active = valid & (mapped >= 0)
    weights = tl.load(Weights + routes, mask=routes < T, other=0.0)
    tl.store(RunIds + routes, tl.where(active, mapped, 0), mask=routes < T)
    tl.store(RunW + routes, tl.where(active, weights, 0.0), mask=routes < T)


@triton.jit
def decide_kernel(
    Topk,
    Weights,
    Step,
    SlotExpert,
    ExpertSlot,
    SlotLastuse,
    SlotFreq,
    Stats,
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
    USE_FREQ: tl.constexpr,
    TRACK_STATS: tl.constexpr,
):
    _apply_lru(
        Topk,
        Step,
        SlotExpert,
        ExpertSlot,
        SlotLastuse,
        SlotFreq,
        Stats,
        Src,
        Dst,
        Count,
        T,
        E,
        K,
        BLOCK_K,
        USE_FREQ,
        TRACK_STATS,
    )
    _remap_routes(Topk, Weights, ExpertSlot, RunIds, RunW, T, E, BLOCK_T)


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
):
    if n == 0:
        tl.store(OutCount, 1)
        # MemFabric expects one zero-length descriptor when every route hits.
        # ExpertPool probes this null-address no-op before enabling sparse_copy.
        tl.store(OutSrcs, 0)
        tl.store(OutDsts, 0)
        tl.store(OutLens, 0)
    else:
        tl.store(OutCount, (n * P).to(tl.uint32))
        table = tl.arange(0, BLOCK_P)
        valid = table < P
        sizes = tl.load(RowBytes + table, mask=valid, other=0)
        for i in range(n):
            expert = tl.load(Src + i).to(tl.int64)
            slot = tl.load(Dst + i).to(tl.int64)
            source = tl.load(Hosts + expert * P + table, mask=valid, other=0)
            destination = tl.load(Gpus + slot * P + table, mask=valid, other=0)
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
    )


@triton.jit
def decide_and_prepare_kernel(
    Topk,
    Weights,
    Step,
    SlotExpert,
    ExpertSlot,
    SlotLastuse,
    SlotFreq,
    Stats,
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
    USE_FREQ: tl.constexpr,
    TRACK_STATS: tl.constexpr,
):
    misses = _apply_lru(
        Topk,
        Step,
        SlotExpert,
        ExpertSlot,
        SlotLastuse,
        SlotFreq,
        Stats,
        Src,
        Dst,
        Count,
        T,
        E,
        K,
        BLOCK_K,
        USE_FREQ,
        TRACK_STATS,
    )
    _remap_routes(Topk, Weights, ExpertSlot, RunIds, RunW, T, E, BLOCK_T)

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
    )


@triton.jit
def precopy_plan_kernel(
    Logits,
    Margin,
    MaxCopies,
    Step,
    SlotExpert,
    ExpertSlot,
    SlotLastuse,
    SlotFreq,
    Src,
    Dst,
    Count,
    Last,
    LastStamp,
    Counts,
    WorkLogits,
    PredIdx,
    PredVal,
    Keep,
    TOP_K: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_FREQ: tl.constexpr,
):
    """Single-program Ascend Triton port of ``paged_experts_precopy_plan_kernel``.

    All loop-carried mutable state lives in small scratch buffers (``WorkLogits``,
    ``PredIdx``, ``PredVal``, ``Keep``) to remain 100% compatible with Triton-Ascend.
    """
    now = tl.load(Step)
    then = tl.load(LastStamp)

    # 1. Tally the previous plan (a copied expert was used iff its slot was stamped > then).
    used = 0
    wasted = 0
    for t in range(K):
        e = tl.load(Last + t)
        if e >= 0:
            sl = tl.load(ExpertSlot + e).to(tl.int32) if e < E else -1
            if (sl >= 0) & (sl < K):
                lu = tl.load(SlotLastuse + sl)
                if lu > then:
                    used += 1
                else:
                    wasted += 1
            else:
                wasted += 1
            tl.store(Last + t, -1)

    # 2. Initialize scratch Keep[K] = 0 and WorkLogits[E] = float32(Logits[E]).
    slots = tl.arange(0, BLOCK_K)
    k_active = slots < K
    tl.store(Keep + slots, 0, mask=k_active)

    offs = tl.arange(0, BLOCK_E)
    e_active = offs < E
    vals = tl.load(Logits + offs, mask=e_active, other=-1.0e30).to(tl.float32)
    tl.store(WorkLogits + offs, vals, mask=e_active)

    max_v = tl.max(vals, 0)
    exps = tl.where(e_active, tl.exp(vals - max_v), 0.0)
    denom = tl.sum(exps, 0)

    # 3. Extract top (TOP_K + 1) logits with lower-ID tie breaking (matches CUDA kernel).
    for r in range(TOP_K + 1):
        cur = tl.load(WorkLogits + offs, mask=e_active, other=-1.0e30)
        bv = tl.max(cur, 0)
        bi = tl.min(tl.where(e_active & (cur == bv), offs, E), 0).to(tl.int32)
        tl.store(PredIdx + r, bi)
        tl.store(PredVal + r, bv)
        if bi < E:
            tl.store(WorkLogits + bi, -1.0e30)

    # 4. Protect every already-resident predicted expert from eviction.
    for j in range(TOP_K):
        e = tl.load(PredIdx + j)
        if (e >= 0) & (e < E):
            sl = tl.load(ExpertSlot + e).to(tl.int32)
            if (sl >= 0) & (sl < K):
                tl.store(Keep + sl, 1)

    # 5. Plan up to MaxCopies missing predicted experts whose softmax margin > Margin.
    val_k = tl.load(PredVal + TOP_K)
    prob_k = tl.exp(val_k - max_v) / denom
    int64_max = 9223372036854775807
    n = 0
    skipped = 0
    for j in range(TOP_K):
        if n < MaxCopies:
            e = tl.load(PredIdx + j)
            if (e >= 0) & (e < E):
                sl = tl.load(ExpertSlot + e).to(tl.int32)
                val_j = tl.load(PredVal + j)
                margin_j = (tl.exp(val_j - max_v) / denom) - prob_k
                if (sl >= 0) | (margin_j <= Margin):
                    skipped += 1
                else:
                    keep_v = tl.load(Keep + slots, mask=k_active, other=1)
                    ages = tl.load(SlotLastuse + slots, mask=k_active, other=0)
                    avail = k_active & (keep_v == 0)
                    if USE_FREQ:
                        freqs = tl.load(SlotFreq + slots, mask=k_active, other=0)
                        eff_age = ages.to(tl.int64) + (freqs.to(tl.int64) * 16)
                    else:
                        eff_age = ages.to(tl.int64)
                    score = tl.where(
                        avail,
                        (eff_age << 16) | slots.to(tl.int64),
                        int64_max,
                    )
                    best = tl.min(score, 0)
                    if best < int64_max:
                        victim = (best & 0xFFFF).to(tl.int32)
                        old = tl.load(SlotExpert + victim).to(tl.int32)
                        if (old >= 0) & (old < E):
                            tl.store(ExpertSlot + old, -1)
                        tl.store(SlotExpert + victim, e)
                        tl.store(ExpertSlot + e, victim)
                        tl.store(SlotLastuse + victim, now)
                        if USE_FREQ:
                            tl.store(SlotFreq + victim, 1)
                        tl.store(Keep + victim, 1)
                        tl.store(Last + n, e)
                        tl.store(Src + n, e)
                        tl.store(Dst + n, victim)
                        n += 1

    tl.store(Count, n)
    tl.store(LastStamp, now)
    tl.store(Counts + 0, tl.load(Counts + 0) + n)
    tl.store(Counts + 1, tl.load(Counts + 1) + used)
    tl.store(Counts + 2, tl.load(Counts + 2) + wasted)
    tl.store(Counts + 3, tl.load(Counts + 3) + skipped)
