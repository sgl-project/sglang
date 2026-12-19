"""Numba-accelerated rank-pair cached swap solver for covariance EPLB.

Adapted from vllm-project/vllm#73582 (covariance_swap.py). Caches the best
cross-rank swap for each rank pair and invalidates only pairs touching the two
ranks modified by the last accepted swap. Falls back to pure Python/NumPy when
Numba is unavailable.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - optional dependency
    _HAS_NUMBA = False

    def njit(*args, **kwargs):
        def _decorator(fn):
            return fn

        return _decorator


@njit(cache=True, nogil=True)
def swap_experts(
    gram: np.ndarray,
    cost: np.ndarray,
    rank: np.ndarray,
    available: np.ndarray,
    max_swaps: int,
    threshold: float,
) -> np.ndarray:
    """Greedily swap expert pairs across ranks using a rank-pair cache.

    Args:
        gram: Symmetric off-diagonal float32 Gram matrix ``[E, E]`` with zero
            diagonal.
        cost: Per-expert rank load inner products ``[E, R]`` (float32),
            ``cost[k, r] = sum_{m in rank r} gram[k, m]``. Mutated in place.
        rank: Current rank owner of each expert ``[E]`` (int64). Mutated in
            place and returned.
        available: Boolean mask ``[E]`` of movable (non-pinned) experts.
        max_swaps: Maximum number of swaps to execute (typically ``E // 2``).
        threshold: Strictly negative acceptance threshold on cost delta
            (``delta < threshold``). Corresponds to
            ``min(-0.5 * R * swap_thresh, -1e-7)``.
    """
    n, ranks = cost.shape
    capacity = n // ranks
    members = np.argsort(rank).reshape(ranks, capacity)
    position = np.empty(n, dtype=np.int64)
    for r in range(ranks):
        for p in range(capacity):
            position[members[r, p]] = p

    deltas = np.empty((ranks, ranks), dtype=np.float64)
    pairs = np.empty((ranks, ranks), dtype=np.int64)
    changed_a = -1
    changed_b = -1
    for step in range(max_swaps):
        best = threshold
        winner = -1
        for a in range(ranks):
            for b in range(a + 1, ranks):
                if (
                    step == 0
                    or a == changed_a
                    or a == changed_b
                    or b == changed_a
                    or b == changed_b
                ):
                    candidate = threshold
                    pair = -1
                    for pa in range(capacity):
                        i = members[a, pa]
                        if not available[i]:
                            continue
                        gain_i = cost[i, b] - cost[i, a]
                        for pb in range(capacity):
                            j = members[b, pb]
                            if not available[j]:
                                continue
                            gain_j = cost[j, a] - cost[j, b]
                            delta = gain_i + gain_j - np.float32(2) * gram[i, j]
                            lo = i if i < j else j
                            hi = j if i < j else i
                            key = lo * n + hi
                            if delta < candidate or (delta == candidate and key < pair):
                                candidate = delta
                                pair = key
                    deltas[a, b] = candidate
                    pairs[a, b] = pair
                value = deltas[a, b]
                key = pairs[a, b]
                if value < best or (value == best and key < winner):
                    best = value
                    winner = key
        if winner < 0:
            break

        i = winner // n
        j = winner % n
        changed_a = rank[i]
        changed_b = rank[j]
        pos_i = position[i]
        pos_j = position[j]
        members[changed_a, pos_i] = j
        members[changed_b, pos_j] = i
        position[i] = pos_j
        position[j] = pos_i
        rank[i] = changed_b
        rank[j] = changed_a
        for k in range(n):
            diff = gram[k, j] - gram[k, i]
            cost[k, changed_a] += diff
            cost[k, changed_b] -= diff
    return rank
