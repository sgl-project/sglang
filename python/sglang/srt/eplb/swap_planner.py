"""Swap-only expert placement planning: greedy slot swaps that move the heaviest expert-parallel rank's load toward
the mean, shared by the models that place their own experts (Muse Spark on ROCm, Inkling-2's --enable-eplb). Pure
numpy and deterministic, so every rank plans the same swaps from the same counts."""

import numpy as np

# Per layer: stop when a swap gains under MIN_GAIN of the mean rank load, or after MAX_SWAPS swaps (each moves
# two experts, ~25 MB apiece).
MAX_SWAPS = 12
MIN_GAIN = 0.005


def plan_swaps(
    load: np.ndarray, num_local: int, max_swaps: int = MAX_SWAPS
) -> list[tuple[int, int]]:
    """Greedy slot swaps lowering the heaviest rank's load; ``load`` is per physical slot (rank = slot // num_local).
    Deterministic: the same counts give the same swaps on every rank."""
    load = load.astype(np.int64).copy()
    ranks = load.size // num_local
    mean = load.sum() / ranks
    swaps = []
    for _ in range(max_swaps):
        rank_load = load.reshape(ranks, num_local).sum(1)
        a = int(np.argmax(rank_load))
        la = load[a * num_local : (a + 1) * num_local]
        best = None
        for b in np.argsort(rank_load, kind="stable"):
            b = int(b)
            if b == a:
                continue
            lb = load[b * num_local : (b + 1) * num_local]
            d = la[:, None] - lb[None, :]
            new_max = np.maximum(rank_load[a] - d, rank_load[b] + d)
            new_max = np.where(
                (d > 0) & (d < rank_load[a] - rank_load[b]),
                new_max,
                np.iinfo(np.int64).max,
            )
            k = int(np.argmin(new_max))
            if best is None or new_max.flat[k] < best[0]:
                best = (
                    int(new_max.flat[k]),
                    a * num_local + k // num_local,
                    b * num_local + k % num_local,
                )
        if best is None or rank_load[a] - best[0] < MIN_GAIN * mean:
            break
        _, i, j = best
        load[[i, j]] = load[[j, i]]
        swaps.append((i, j))
    return swaps


def plan_swaps_joint(
    loads: np.ndarray, num_local: int, max_swaps: int = MAX_SWAPS
) -> list[tuple[int, int]]:
    """``plan_swaps`` for several loads per slot (rows [k, slots]): a rank's cost is its largest load relative to that
    load's mean over ranks, and each swap lowers the heaviest rank's cost the most. Deterministic."""
    loads = loads.astype(np.float64)
    ranks = loads.shape[1] // num_local
    means = loads.sum(1, keepdims=True) / ranks
    norm = loads / np.where(means > 0, means, 1.0)
    swaps = []
    for _ in range(max_swaps):
        rank_load = norm.reshape(-1, ranks, num_local).sum(2)  # [k, ranks]
        cost = rank_load.max(0)
        a = int(np.argmax(cost))
        la = norm[:, a * num_local : (a + 1) * num_local]
        best = None
        for b in np.argsort(cost, kind="stable"):
            b = int(b)
            if b == a:
                continue
            lb = norm[:, b * num_local : (b + 1) * num_local]
            d = la[:, :, None] - lb[:, None, :]  # [k, slot of a, slot of b]
            new_a = (rank_load[:, a, None, None] - d).max(0)
            new_b = (rank_load[:, b, None, None] + d).max(0)
            new_max = np.maximum(new_a, new_b)
            k = int(np.argmin(new_max))
            if best is None or new_max.flat[k] < best[0]:
                best = (
                    float(new_max.flat[k]),
                    a * num_local + k // num_local,
                    b * num_local + k % num_local,
                )
        if best is None or cost[a] - best[0] < MIN_GAIN:
            break
        _, i, j = best
        norm[:, [i, j]] = norm[:, [j, i]]
        swaps.append((i, j))
    return swaps


def source_slots(swaps: list[tuple[int, int]], num_experts: int) -> list[int]:
    """src[p] = the slot whose expert ends up in slot p after applying ``swaps`` in order."""
    src = list(range(num_experts))
    for i, j in swaps:
        src[i], src[j] = src[j], src[i]
    return src
