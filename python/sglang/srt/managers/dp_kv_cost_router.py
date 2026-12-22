# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""KV-cost best-fit load balancer for Attention Data Parallelism (ADP / DEP).

In lockstep DP-attention decode (e.g., DEP16 with MoE all-gather / reduce-scatter
collectives at every layer), every step waits for:
  1. the straggler rank with the highest decode attention step cost
     ``C(r) = req_cost_a * num_reqs[r] + kv_cost_b * total_kv_tokens[r]``, and
  2. the rank with the highest request count (which determines MAX_LEN MoE
     padding across all ranks).

This module implements:
  - Per-rank linear KV step-cost modeling (``a + b * sum(kv_lens)``),
  - Best-fit placement beneath the current max-cost ceiling (packing shorter
    requests into partially loaded ranks while preserving low-KV ranks for
    incoming long-context prompts),
  - Largest-first batch placement for micro-bursts, and
  - Windowed admission with a starvation guard when queue depth exceeds free
    capacity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

# Default fixed per-request cost (in KV-token equivalents): models SWA 2K window
# + DFlash2 draft + per-request attention metadata overhead on Muse Spark.
DEFAULT_REQ_COST_A = 2048.0
DEFAULT_KV_COST_B = 1.0
DEFAULT_WINDOW_SIZE = 32
DEFAULT_MAX_SKIPPED_ROUNDS = 64


@dataclass(frozen=True)
class KVCostModel:
    """Linear lockstep decode-step cost model: ``a * num_reqs + b * kv_tokens``."""

    req_cost_a: float = DEFAULT_REQ_COST_A
    kv_cost_b: float = DEFAULT_KV_COST_B
    window_size: int = DEFAULT_WINDOW_SIZE
    max_skipped_rounds: int = DEFAULT_MAX_SKIPPED_ROUNDS

    def __post_init__(self) -> None:
        if self.req_cost_a < 0.0 or not math.isfinite(self.req_cost_a):
            raise ValueError(
                f"req_cost_a must be finite and >= 0, got {self.req_cost_a!r}"
            )
        if self.kv_cost_b < 0.0 or not math.isfinite(self.kv_cost_b):
            raise ValueError(
                f"kv_cost_b must be finite and >= 0, got {self.kv_cost_b!r}"
            )
        if self.req_cost_a == 0.0 and self.kv_cost_b == 0.0:
            raise ValueError("At least one of req_cost_a or kv_cost_b must be > 0")
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size!r}")
        if self.max_skipped_rounds < 1:
            raise ValueError(
                f"max_skipped_rounds must be >= 1, got {self.max_skipped_rounds!r}"
            )

    def rank_cost(self, num_requests: int, total_kv_tokens: int) -> float:
        clamped_reqs = max(0, int(num_requests))
        clamped_kv = max(0, int(total_kv_tokens))
        return self.req_cost_a * clamped_reqs + self.kv_cost_b * clamped_kv

    def request_delta(self, kv_tokens: int) -> float:
        clamped_kv = max(0, int(kv_tokens))
        return self.req_cost_a + self.kv_cost_b * clamped_kv


def _resolve_open_ranks(
    num_ranks: int,
    rank_num_requests: Sequence[int],
    active_ranks: Optional[Sequence[int]],
    max_requests_per_rank: Optional[Sequence[int] | int],
) -> list[int]:
    """Return active ranks in deterministic order, preferring ranks below cap."""
    if num_ranks <= 0:
        return []

    if active_ranks is None:
        candidates = list(range(num_ranks))
    else:
        seen: set[int] = set()
        candidates = []
        for rank in active_ranks:
            if 0 <= rank < num_ranks and rank not in seen:
                seen.add(rank)
                candidates.append(rank)

    if not candidates:
        return []

    if max_requests_per_rank is None:
        return candidates

    if isinstance(max_requests_per_rank, int):
        if max_requests_per_rank <= 0:
            return candidates
        below_cap = [
            rank
            for rank in candidates
            if rank_num_requests[rank] < max_requests_per_rank
        ]
        return below_cap

    below_cap = [
        rank
        for rank in candidates
        if max_requests_per_rank[rank] <= 0
        or rank_num_requests[rank] < max_requests_per_rank[rank]
    ]
    return below_cap


def _compute_count_cap(
    open_ranks: Sequence[int],
    rank_num_requests: Sequence[int],
    num_incoming: int,
) -> int:
    if not open_ranks:
        return 0
    current_max = max(rank_num_requests[rank] for rank in open_ranks)
    total_after = sum(rank_num_requests[rank] for rank in open_ranks) + max(
        0, num_incoming
    )
    fair_share = math.ceil(total_after / len(open_ranks))
    return max(current_max, fair_share)


def select_best_fit_rank(
    kv_tokens: int,
    rank_kv_tokens: Sequence[int],
    rank_num_requests: Sequence[int],
    *,
    active_ranks: Optional[Sequence[int]] = None,
    cost_model: KVCostModel = KVCostModel(),
    count_cap: Optional[int] = None,
    max_requests_per_rank: Optional[Sequence[int] | int] = None,
    allow_over_capacity_fallback: bool = True,
) -> int:
    """Pick the DP rank minimizing lockstep step-cost ceiling via Best-Fit.

    Among open ranks that stay at or below both ``count_cap`` and the current
    maximum rank cost ``max_cost``, selects the rank leaving the **smallest
    remaining slack** beneath ``max_cost`` (packing short/medium requests into
    partially loaded ranks so low-KV ranks remain free for long prompts).
    If every rank would raise ``max_cost`` or exceed ``count_cap``, selects the
    rank causing the smallest increase to the lockstep ceiling.
    """
    num_ranks = len(rank_kv_tokens)
    if num_ranks == 0 or len(rank_num_requests) != num_ranks:
        raise ValueError(
            "rank_kv_tokens and rank_num_requests must be non-empty and equal length."
        )

    open_ranks = _resolve_open_ranks(
        num_ranks, rank_num_requests, active_ranks, max_requests_per_rank
    )
    if not open_ranks:
        if allow_over_capacity_fallback:
            open_ranks = _resolve_open_ranks(
                num_ranks, rank_num_requests, active_ranks, None
            )
        if not open_ranks:
            raise ValueError("No active DP ranks available for routing.")

    effective_cap = (
        count_cap
        if count_cap is not None
        else _compute_count_cap(open_ranks, rank_num_requests, num_incoming=1)
    )
    rank_costs = {
        rank: cost_model.rank_cost(rank_num_requests[rank], rank_kv_tokens[rank])
        for rank in open_ranks
    }
    max_cost = max(rank_costs.values())
    delta_cost = cost_model.request_delta(kv_tokens)

    def sort_key(rank: int) -> tuple[int, float, float, int, int]:
        count_rise = max(0, (rank_num_requests[rank] + 1) - effective_cap)
        projected = rank_costs[rank] + delta_cost
        cost_rise = max(0.0, projected - max_cost)
        if count_rise == 0 and cost_rise == 0.0:
            # Best-fit under ceiling: smallest remaining slack first.
            slack = max_cost - projected
            return (0, 0.0, slack, rank_num_requests[rank], rank)
        return (count_rise, cost_rise, rank_costs[rank], rank_num_requests[rank], rank)

    return min(open_ranks, key=sort_key)


def plan_kv_cost_batch_placement(
    candidate_kv_tokens: Sequence[int],
    rank_kv_tokens: Sequence[int],
    rank_num_requests: Sequence[int],
    *,
    active_ranks: Optional[Sequence[int]] = None,
    cost_model: KVCostModel = KVCostModel(),
    max_requests_per_rank: Optional[Sequence[int] | int] = None,
    allow_over_capacity_fallback: bool = True,
) -> list[tuple[int, int]]:
    """Plan DP rank placement for a batch of arriving requests.

    Places candidates **largest KV first** using Best-Fit beneath the evolving
    lockstep cost ceiling, preserving original-index determinism on ties.

    Returns:
        List of ``(candidate_index, target_rank)`` pairs in placement order.
    """
    if not candidate_kv_tokens:
        return []

    num_ranks = len(rank_kv_tokens)
    if num_ranks == 0 or len(rank_num_requests) != num_ranks:
        raise ValueError(
            "rank_kv_tokens and rank_num_requests must be non-empty and equal length."
        )

    open_ranks = _resolve_open_ranks(
        num_ranks, rank_num_requests, active_ranks, max_requests_per_rank
    )
    if not open_ranks:
        if allow_over_capacity_fallback:
            open_ranks = _resolve_open_ranks(
                num_ranks, rank_num_requests, active_ranks, None
            )
        if not open_ranks:
            raise ValueError("No active DP ranks available for batch routing.")

    loads = [max(0, int(v)) for v in rank_kv_tokens]
    counts = [max(0, int(v)) for v in rank_num_requests]
    count_cap = _compute_count_cap(open_ranks, counts, len(candidate_kv_tokens))

    order = sorted(
        range(len(candidate_kv_tokens)),
        key=lambda idx: (-max(0, int(candidate_kv_tokens[idx])), idx),
    )

    plan: list[tuple[int, int]] = []
    for idx in order:
        kv_len = max(0, int(candidate_kv_tokens[idx]))
        target_rank = select_best_fit_rank(
            kv_len,
            loads,
            counts,
            active_ranks=active_ranks,
            cost_model=cost_model,
            count_cap=count_cap,
            max_requests_per_rank=max_requests_per_rank,
            allow_over_capacity_fallback=allow_over_capacity_fallback,
        )
        plan.append((idx, target_rank))
        loads[target_rank] += kv_len
        counts[target_rank] += 1

    return plan


def plan_kv_cost_windowed_admission(
    candidate_kv_tokens: Sequence[int],
    candidate_skipped_rounds: Sequence[int],
    rank_kv_tokens: Sequence[int],
    rank_num_requests: Sequence[int],
    *,
    max_requests_per_rank: int,
    max_new_requests: int,
    active_ranks: Optional[Sequence[int]] = None,
    cost_model: KVCostModel = KVCostModel(),
) -> list[tuple[int, int]]:
    """Plan bounded admission from a waiting queue window with starvation guard.

    Mirrors TRT-LLM's KV-balanced ADP admission (``place=bestfit`` + sliding
    window + starvation age cap), generalized to the linear step-cost model
    ``a * num_reqs + b * kv_tokens``:
      1. If all windowed candidates fit within ``budget``, place all of them
         largest-first via Best-Fit.
      2. Otherwise, admit aged/forced candidates (``skipped >= max_skipped_rounds``)
         first via Best-Fit, then greedily pick ``(candidate, rank)`` pairs that
         bring the rank closest to the projected post-round mean step cost while
         obeying ``count_cap``.
    """
    if not candidate_kv_tokens or max_new_requests <= 0 or max_requests_per_rank <= 0:
        return []

    num_ranks = len(rank_kv_tokens)
    if num_ranks == 0 or len(rank_num_requests) != num_ranks:
        raise ValueError(
            "rank_kv_tokens and rank_num_requests must be non-empty and equal length."
        )
    if len(candidate_skipped_rounds) != len(candidate_kv_tokens):
        raise ValueError(
            "candidate_skipped_rounds must match candidate_kv_tokens length."
        )

    open_ranks = _resolve_open_ranks(
        num_ranks, rank_num_requests, active_ranks, max_requests_per_rank
    )
    if not open_ranks:
        return []

    free_slots = sum(
        max(0, max_requests_per_rank - rank_num_requests[r]) for r in open_ranks
    )
    window_len = min(len(candidate_kv_tokens), max(cost_model.window_size, free_slots))
    budget = min(max_new_requests, free_slots, window_len)
    if budget <= 0:
        return []

    window_kv = [max(0, int(candidate_kv_tokens[i])) for i in range(window_len)]
    if budget == window_len:
        return plan_kv_cost_batch_placement(
            window_kv,
            rank_kv_tokens,
            rank_num_requests,
            active_ranks=active_ranks,
            cost_model=cost_model,
            max_requests_per_rank=max_requests_per_rank,
            allow_over_capacity_fallback=False,
        )

    loads = [max(0, int(v)) for v in rank_kv_tokens]
    counts = [max(0, int(v)) for v in rank_num_requests]
    count_cap = _compute_count_cap(open_ranks, counts, budget)
    remaining = list(range(window_len))
    plan: list[tuple[int, int]] = []

    avg_delta = (
        sum(cost_model.request_delta(window_kv[i]) for i in remaining) / len(remaining)
    )
    total_existing_cost = sum(
        cost_model.rank_cost(counts[r], loads[r]) for r in open_ranks
    )
    target_mean_cost = (total_existing_cost + avg_delta * budget) / len(open_ranks)

    for _ in range(budget):
        current_open = _resolve_open_ranks(
            num_ranks, counts, active_ranks, max_requests_per_rank
        )
        if not current_open or not remaining:
            break

        forced = [
            i
            for i in remaining
            if candidate_skipped_rounds[i] >= cost_model.max_skipped_rounds
        ]
        if forced:
            chosen_idx = forced[0]
            chosen_rank = select_best_fit_rank(
                window_kv[chosen_idx],
                loads,
                counts,
                active_ranks=current_open,
                cost_model=cost_model,
                count_cap=count_cap,
                max_requests_per_rank=max_requests_per_rank,
                allow_over_capacity_fallback=False,
            )
        else:
            _, _, chosen_idx, chosen_rank = min(
                (
                    max(0, (counts[r] + 1) - count_cap),
                    abs(
                        (
                            cost_model.rank_cost(counts[r], loads[r])
                            + cost_model.request_delta(window_kv[i])
                        )
                        - target_mean_cost
                    ),
                    i,
                    r,
                )
                for r in current_open
                for i in remaining
            )

        plan.append((chosen_idx, chosen_rank))
        loads[chosen_rank] += window_kv[chosen_idx]
        counts[chosen_rank] += 1
        remaining.remove(chosen_idx)

    return plan
