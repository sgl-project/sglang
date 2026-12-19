"""Covariance EPLB for routed experts.

Counts are in *installed physical slot* order. Planning in this coordinate
system avoids a scatter into logical order and makes a swap a pair of slot IDs.
The online policy and noise/payback gates follow vllm-project/vllm#73582.
"""

import math

import numpy as np


def _work(counts, block_m):
    if block_m < 0 or counts.ndim != 2 or (counts < 0).any():
        raise ValueError("Expected a nonnegative block size and [step,slot] counts")
    x = counts.astype(np.float64)
    if block_m:
        x = (x > 0) + np.ceil(x / block_m)
    return x


def load_gram(counts: np.ndarray, ranks: int, block_m: int) -> np.ndarray:
    """Normalized second moments, weighted by total work in each step.

    block_m=0 selects the linear token-cost control. A positive block_m
    charges one weight-read unit per active expert plus its GEMM tiles.
    """
    return _gram(_work(counts, block_m), ranks)


def _gram(x, ranks):
    # The caller supplies a private float64 work matrix. Normalize in place.
    total = x.sum(axis=1)
    x /= np.sqrt(np.maximum(total, 1))[:, None]
    return (x.T @ x) * (ranks**2 / max(total.sum(), 1))


def plan_swaps(
    counts,
    ranks,
    block_m,
    interval,
    max_swaps,
    payback,
    layout=None,
    *,
    recent=False,
    ranks_per_node=None,
    cross_node_cost=0,
):
    """Return disjoint slot pairs. Every exchange is between distinct ranks.

    With recent=True, steps must run from oldest to newest.
    For contiguous ranks on equal-sized nodes, the optional locality
    cost charges extra routed tokens per moved expert crossing a node.
    Compare benefits after transport while retaining raw gains for noise gates.
    A disjoint plan bounds the bytes in flight, preserves every unaffected
    slot, and makes each rank's send/receive counts symmetric per peer.
    """
    _, experts = counts.shape
    if (
        ranks < 2
        or not experts
        or experts % ranks
        or interval < 1
        or max_swaps < 1
        or payback < 0
    ):
        raise ValueError("Invalid Cov-EPLB topology or migration budget")
    if cross_node_cost < 0 or (
        cross_node_cost
        and (not ranks_per_node or ranks_per_node < 1 or ranks % ranks_per_node)
    ):
        raise ValueError("Expected non-negative migration costs and equal nodes")
    total = counts.sum(axis=1)
    active = np.count_nonzero(total)
    if not active:
        return []
    capacity = experts // ranks
    forecast = float(total.sum()) * interval / (active * ranks)
    work = _work(counts, block_m)
    if recent:
        # Blend normalized token and tile shares equally. This keeps
        # weight-read costs while smoothing discontinuities at tile edges.
        # Three half-lives across the window emphasize recent routing.
        valid = total > 0
        work = work[valid]
        if block_m:
            scale = work.sum(axis=1) / total[valid]
            work = 0.5 * (work + counts[valid] * scale[:, None])
        decay = np.exp2(np.linspace(0.0, -3.0, active)[::-1])
        work *= decay[:, None]
        # Effective sample size accounts for the higher weight of late steps.
        active = decay.sum() ** 2 / (decay @ decay)

    gram = _gram(work, ranks)
    owners = np.arange(experts) // capacity
    # cols[i,r] is the inner product of expert i and the total load of r.
    cols = gram.reshape(experts, ranks, capacity).sum(axis=2)
    idx = np.arange(experts)
    old = max(0.0, cols[idx, owners].sum() / ranks - 1.0)
    if forecast * math.sqrt(old) <= 2 * payback:
        return []
    diag = np.diag(gram)
    # Only the upper triangle of rank pairs can produce a useful swap.
    # Represent each pair by its capacity x capacity block. This avoids
    # materializing three expert x expert matrices at every iteration.
    left, right = np.triu_indices(ranks, 1)
    local = None
    if cross_node_cost and ranks_per_node < ranks:
        local = left // ranks_per_node == right // ranks_per_node
    dots = gram.reshape(ranks, capacity, ranks, capacity).transpose(0, 2, 1, 3)[
        left, right
    ]
    norm = diag.reshape(ranks, capacity)
    distance = norm[left, :, None] + norm[right, None, :] - 2 * dots
    floor = 2 / (experts * math.sqrt(active))
    available = np.ones(experts, dtype=bool)
    if layout is not None:
        # Keep every copy of a replicated logical expert pinned. It still
        # contributes to its owner's load. Its per-source dispatch stays valid.
        available = np.bincount(layout)[layout] == 1
    available = available.reshape(ranks, capacity)
    swaps = []
    gain = 0.0
    cost = 0.0
    best_net = 0.0
    keep = 0
    for _ in range(min(max_swaps, experts // 2)):
        # The drop in rank variance equals twice the sum of each expert's
        # preference for its current load, less their squared distance, / R.
        pref = (cols[idx, owners, None] - cols).reshape(ranks, capacity, ranks)
        pref[~available] = -np.inf
        improvement = (
            pref[left, :, right][:, :, None]
            + pref[right, :, left][:, None, :]
            - distance
        ) * (2.0 / ranks)
        values = improvement.reshape(len(left), -1)
        best = values.argmax(axis=1)
        scores = values[np.arange(len(left)), best]
        score = scores.max()
        if score <= floor:
            break
        if local is not None:
            # Best raw gain per rank pair is already known. Compare the
            # projected savings of local and remote pairs in token units.
            residual_std = np.sqrt(np.maximum(0, old - gain - scores))
            loss = forecast * residual_std + 2 * cross_node_cost * (~local)
            loss[scores <= floor] = np.inf
            scores[loss > loss.min()] = -np.inf
            score = scores.max()
        # Resolve ties in physical slot order, even across rank pairs.
        tied = np.flatnonzero(scores == score)
        a = left[tied] * capacity + best[tied] // capacity
        b = right[tied] * capacity + best[tied] % capacity
        k = np.argmin(a * experts + b)
        i, j = a[k], b[k]
        gain += score
        swaps.append((int(i), int(j)))
        cost += 2 * payback
        if local is not None and not local[tied[k]]:
            cost += 2 * cross_node_cost
        # Prefer the prefix with the greatest projected net savings. A
        # marginal fourth swap should not cancel three profitable ones.
        if recent and gain >= 0.5 * old / math.sqrt(active):
            saved = forecast * (math.sqrt(old) - math.sqrt(max(0.0, old - gain)))
            net = saved - cost
            if net > best_net:
                best_net = net
                keep = len(swaps)
        available.flat[[i, j]] = False
        change = gram[:, j] - gram[:, i]
        cols[:, owners[i]] += change
        cols[:, owners[j]] -= change
    if recent:
        return swaps[:keep]
    if not swaps or gain < 0.5 * old / math.sqrt(active):
        return []
    saved = forecast * (math.sqrt(old) - math.sqrt(max(0.0, old - gain)))
    return swaps if saved > cost else []


def plan_placement(
    counts: np.ndarray,
    ranks: int,
    block_m: int,
    layout: np.ndarray,
    *,
    recent: bool = False,
    max_swaps: int | None = None,
) -> np.ndarray | None:
    """Compute a new physical-to-logical map using the Numba cached swap solver.

    Uses the single per-pair statistical noise threshold from vllm#73582:
        Delta V > max(2 / (E * sqrt(N)), 2e-7 / R)
    with no payback hyperparameter. Stationary experts remain in their slots;
    replicated logical experts are pinned while still contributing to rank load.
    Returns ``None`` if no improving swap exceeds the threshold.
    """
    _, experts = counts.shape
    if ranks < 2 or not experts or experts % ranks:
        raise ValueError("Invalid Cov-EPLB topology")
    total = counts.sum(axis=1)
    active = float(np.count_nonzero(total))
    if not active:
        return None
    capacity = experts // ranks
    work = _work(counts, block_m)
    if recent:
        valid = total > 0
        work = work[valid]
        if block_m:
            scale = work.sum(axis=1) / total[valid]
            work = 0.5 * (work + counts[valid] * scale[:, None])
        decay = np.exp2(np.linspace(0.0, -3.0, int(active))[::-1])
        work *= decay[:, None]
        active = float(decay.sum() ** 2 / (decay @ decay))

    gram = _gram(work, ranks)
    return plan_placement_from_gram(gram, active, ranks, layout, max_swaps=max_swaps)


def plan_placement_from_gram(
    gram: np.ndarray,
    active: float,
    ranks: int,
    layout: np.ndarray,
    *,
    max_swaps: int | None = None,
) -> np.ndarray | None:
    """Solve expert placement directly from a precomputed ``[E, E]`` Gram matrix."""
    experts = gram.shape[0]
    if ranks < 2 or not experts or experts % ranks or active <= 0:
        return None
    capacity = experts // ranks
    gram = 0.5 * (gram + gram.T)
    off_diag = gram.astype(np.float32, copy=True)
    np.fill_diagonal(off_diag, 0.0)

    rank = np.arange(experts, dtype=np.int64) // capacity
    cost = off_diag.reshape(experts, ranks, capacity).sum(axis=2)
    available = np.bincount(layout)[layout] == 1

    swap_thresh = 2.0 / (experts * math.sqrt(active))
    threshold = min(-0.5 * ranks * swap_thresh, -1e-7)
    budget = experts // 2 if max_swaps is None else min(max_swaps, experts // 2)

    from sglang.srt.eplb.covariance_swap import swap_experts

    best_rank = swap_experts(
        off_diag, cost, rank.copy(), available.astype(np.bool_), budget, threshold
    )
    if np.array_equal(best_rank, rank):
        return None

    moved = best_rank != rank
    incoming = np.flatnonzero(moved)
    order = np.argsort(best_rank[incoming], kind="stable")
    out = layout.copy()
    out[moved] = layout[incoming[order]]
    return out


def transfer_groups(plan, ranks, capacity, chunk):
    """Group layers to reduce the maximum bytes a single rank must exchange.

    DeepSeek V4.1 has the same routed expert size in every layer. All ranks
    know the complete plan, so scheduling needs no additional communication.
    """
    adaptive = chunk is None
    if adaptive:
        chunk = 2
    ids = sorted(plan)
    default = [ids[i : i + chunk] for i in range(0, len(ids), chunk)]
    if chunk == 1 or len(default) < 2:
        return default
    moves = np.zeros((max(ids) + 1, ranks), dtype=np.int32)
    for layer in ids:
        for a, b in plan[layer]:
            moves[layer, a // capacity] += 1
            moves[layer, b // capacity] += 1
    peak = moves.max(axis=1)
    pending = sorted(ids, key=lambda i: (-peak[i], -len(plan[i]), i))
    groups = []
    while pending:
        group = [pending.pop(0)]
        total = moves[group[0]].copy()
        while pending and len(group) < chunk:
            # Pack heavy layers with disjoint senders. Minimize the
            # increase over the candidate's own peak, then rank overlap.
            candidates = moves[pending]
            cost = (candidates + total).max(axis=1) - peak[pending]
            index = np.lexsort((candidates @ total, cost))[0]
            group.append(pending.pop(index))
            total += moves[group[-1]]
        groups.append(group)

    def metrics(order):
        per_chunk = np.stack([moves[group].sum(axis=0) for group in order])
        return (
            per_chunk.max(),
            per_chunk.max(axis=1).sum(),
            per_chunk.max(axis=0).sum(),
        )

    before, after = metrics(default), metrics(groups)
    if not (before != after and all(a <= b for a, b in zip(after, before))):
        groups = default
    if not adaptive:
        return groups

    # A late rebalance often has just one pair per layer. Fit those layers
    # into the unused space of earlier chunks. Keep each rank's allocation
    # and the busiest chunk's total bytes bounded by the two-layer schedule.
    baseline = np.stack([moves[group].sum(axis=0) for group in groups])
    limits = baseline.max(axis=0)
    max_total = baseline.sum(axis=1).max()
    bins = np.zeros_like(baseline)
    packed = []
    for i in sorted(ids, key=lambda i: (-peak[i], -len(plan[i]), i)):
        options = bins[: len(packed) + 1] + moves[i]
        fit = (options <= limits).all(axis=1) & (options.sum(axis=1) <= max_total)
        if not fit.any():
            return groups
        # First fit in descending order. Prefer already used chunks.
        slot = int(fit.argmax())
        if slot == len(packed):
            packed.append([])
        packed[slot].append(i)
        bins[slot] = options[slot]
    if (
        len(packed) < len(groups)
        and bins.max(axis=1).sum() <= baseline.max(axis=1).sum()
    ):
        return packed
    return groups
