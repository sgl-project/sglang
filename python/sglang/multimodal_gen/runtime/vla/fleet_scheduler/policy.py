# SPDX-License-Identifier: Apache-2.0
"""Buffer-aware, EDF, and FIFO dispatch policies for multi-robot action fleets."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import msgspec

from sglang.multimodal_gen.runtime.vla.fleet_scheduler.predictor import GpuTimePredictor

ActionFleetSchedulingPolicy = Literal["fifo", "edf", "buffer_aware"]
VALID_FLEET_POLICIES: tuple[ActionFleetSchedulingPolicy, ...] = (
    "fifo",
    "edf",
    "buffer_aware",
)

# Minimum safe slack margin (ms) required before holding a batch for batching delay.
_MIN_HOLD_MARGIN_MS = 1.0


class ActionFleetSchedulerConfig(msgspec.Struct, frozen=True):
    """Configuration for multi-robot action fleet scheduling."""

    policy: ActionFleetSchedulingPolicy = "fifo"
    drop_expired: bool = False
    initial_gpu_time_ms: float = 50.0
    ema_alpha: float = 0.25

    def __post_init__(self) -> None:
        if self.policy not in VALID_FLEET_POLICIES:
            raise ValueError(
                f"action_fleet_scheduling_policy must be one of {VALID_FLEET_POLICIES}, "
                f"got {self.policy!r}"
            )
        if not math.isfinite(self.initial_gpu_time_ms) or self.initial_gpu_time_ms <= 0:
            raise ValueError(
                "action_fleet_initial_gpu_time_ms must be positive and finite, "
                f"got {self.initial_gpu_time_ms!r}"
            )
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {self.ema_alpha!r}")


class FleetCandidate(msgspec.Struct, frozen=True):
    """Normalized scheduler view of one queued action request."""

    queue_index: int
    arrival_s: float
    sequence: int
    num_inference_steps: int
    deadline_ms: float | None = None
    buffer_remaining_ms: float | None = None

    def remaining_budget_ms(self, now_s: float) -> float:
        """Remaining time in ms before underrun or deadline expiry."""
        elapsed_ms = max(0.0, (now_s - self.arrival_s) * 1000.0)
        budgets: list[float] = []
        if self.buffer_remaining_ms is not None:
            budgets.append(self.buffer_remaining_ms - elapsed_ms)
        if self.deadline_ms is not None:
            budgets.append(self.deadline_ms - elapsed_ms)
        return min(budgets) if budgets else math.inf

    def effective_deadline_s(self) -> float:
        """Absolute expiry timestamp on the monotonic clock, or inf if unbounded."""
        limits: list[float] = []
        if self.buffer_remaining_ms is not None:
            limits.append(self.arrival_s + self.buffer_remaining_ms / 1000.0)
        if self.deadline_ms is not None:
            limits.append(self.arrival_s + self.deadline_ms / 1000.0)
        return min(limits) if limits else math.inf


class FleetDispatchDecision(msgspec.Struct, frozen=True):
    """Pure dispatch decision over the waiting window before the next barrier."""

    selected_indices: tuple[int, ...]
    expired_indices: tuple[int, ...]
    hold_for_batch: bool
    predicted_gpu_ms: float | None = None
    head_slack_ms: float | None = None
    hold_wait_s: float | None = None


class _PlannedBatch(msgspec.Struct, frozen=True):
    members: tuple[FleetCandidate, ...]
    cost_ms: float
    deadline_ms: float
    earliest_arrival_s: float
    earliest_sequence: int


def _select_buffer_aware_members(
    live: Sequence[FleetCandidate],
    *,
    now_s: float,
    predictor: GpuTimePredictor,
    dynamic_batching_enabled: bool,
    max_batch_size: int,
    can_batch: Callable[[int, int], bool] | None,
    can_admit: Callable[[list[int], int], bool] | None,
    is_batch_full: Callable[[list[int]], bool] | None,
) -> list[FleetCandidate]:
    """Select the next batch using Lawler-Moore exact batch-aware scheduling.

    Under feasible load, dispatches in earliest-deadline-first (Jackson EDD)
    order, which guarantees zero underruns whenever any zero-underrun schedule
    exists. Under overload, packs deadline-safe compatible batches and runs
    exact Lawler-Moore dynamic programming (``1 || sum w_b U_b`` with batch
    weight ``w_b = len(members)``), maximizing the exact number of robots
    finishing before buffer underrun while minimizing cumulative GPU time.
    """
    feasible: list[FleetCandidate] = []
    unbounded: list[FleetCandidate] = []
    unfeasible: list[FleetCandidate] = []
    for cand in live:
        rem_ms = cand.remaining_budget_ms(now_s)
        if not math.isfinite(rem_ms):
            unbounded.append(cand)
        elif rem_ms >= predictor.predict_ms(1, cand.num_inference_steps):
            feasible.append(cand)
        else:
            unfeasible.append(cand)

    if not feasible:
        if unbounded:
            pool = sorted(unbounded, key=lambda c: (c.arrival_s, c.sequence))
        else:
            # Order already-unfeasible robots by least tardiness to minimize recovery lag.
            pool = sorted(
                unfeasible,
                key=lambda c: (
                    -(
                        c.remaining_budget_ms(now_s)
                        - predictor.predict_ms(1, c.num_inference_steps)
                    ),
                    c.arrival_s,
                    c.sequence,
                ),
            )
        head = pool[0]
        selected = [head]
        selected_qidx = [head.queue_index]
        if (
            dynamic_batching_enabled
            and max_batch_size > 1
            and can_batch is not None
            and can_batch(head.queue_index, head.queue_index)
        ):
            for cand in pool[1:]:
                if len(selected) >= max_batch_size:
                    break
                if is_batch_full is not None and is_batch_full(selected_qidx):
                    break
                if not can_batch(head.queue_index, cand.queue_index):
                    continue
                if can_admit is not None and not can_admit(
                    selected_qidx, cand.queue_index
                ):
                    continue
                selected.append(cand)
                selected_qidx.append(cand.queue_index)
        return selected

    # Order feasible robots by earliest remaining budget (Jackson EDD).
    feasible.sort(key=lambda c: (c.remaining_budget_ms(now_s), c.arrival_s, c.sequence))

    # Pack deadline-safe compatible batches greedily in EDD order.
    used: set[int] = set()
    batches: list[_PlannedBatch] = []
    for i, head in enumerate(feasible):
        if i in used:
            continue
        used.add(i)
        members: list[FleetCandidate] = [head]
        member_qidx: list[int] = [head.queue_index]
        if (
            dynamic_batching_enabled
            and max_batch_size > 1
            and can_batch is not None
            and can_batch(head.queue_index, head.queue_index)
        ):
            for j in range(i + 1, len(feasible)):
                if len(members) >= max_batch_size:
                    break
                if j in used:
                    continue
                if is_batch_full is not None and is_batch_full(member_qidx):
                    break
                cand = feasible[j]
                if not can_batch(head.queue_index, cand.queue_index):
                    continue
                if can_admit is not None and not can_admit(
                    member_qidx, cand.queue_index
                ):
                    continue
                next_steps = max(m.num_inference_steps for m in members + [cand])
                next_cost = predictor.predict_ms(len(members) + 1, next_steps)
                # Keep every member in the batch strictly feasible.
                if all(
                    m.remaining_budget_ms(now_s) >= next_cost for m in members + [cand]
                ):
                    members.append(cand)
                    member_qidx.append(cand.queue_index)
                    used.add(j)
        batch_steps = max(m.num_inference_steps for m in members)
        cost_ms = predictor.predict_ms(len(members), batch_steps)
        deadline_ms = min(m.remaining_budget_ms(now_s) for m in members)
        batches.append(
            _PlannedBatch(
                members=tuple(members),
                cost_ms=cost_ms,
                deadline_ms=deadline_ms,
                earliest_arrival_s=min(m.arrival_s for m in members),
                earliest_sequence=min(m.sequence for m in members),
            )
        )

    # Exact Lawler-Moore DP for 1 || sum w_b U_b (w_b = len(b.members)) over
    # deadline-ordered batches: maximizes total robots finishing before underrun,
    # tie-breaking by minimum cumulative GPU time, then earliest deadline.
    batches.sort(
        key=lambda b: (b.deadline_ms, b.earliest_arrival_s, b.earliest_sequence)
    )
    total_robots = sum(len(b.members) for b in batches)
    if total_robots <= 128:
        inf = math.inf
        dp = [inf] * (total_robots + 1)
        dp[0] = 0.0
        # Backpointer per batch index and robot count: True if batch b was taken.
        taken: list[list[bool]] = []
        max_w = 0
        for batch in batches:
            row = [False] * (total_robots + 1)
            w_b = len(batch.members)
            p_b = batch.cost_ms
            d_b = batch.deadline_ms
            for w in range(max_w, -1, -1):
                if dp[w] == inf:
                    continue
                cand_t = dp[w] + p_b
                if cand_t <= d_b and cand_t < dp[w + w_b]:
                    dp[w + w_b] = cand_t
                    row[w + w_b] = True
            max_w += w_b
            taken.append(row)

        best_w = max(w for w in range(total_robots + 1) if dp[w] < inf)
        surviving: list[_PlannedBatch] = []
        rem_w = best_w
        for idx in range(len(batches) - 1, -1, -1):
            if taken[idx][rem_w]:
                surviving.append(batches[idx])
                rem_w -= len(batches[idx].members)
        surviving.reverse()
        return list(surviving[0].members)

    # Fallback for very large queues (>128 feasible robots): weighted Moore-Hodgson.
    accepted: list[_PlannedBatch] = []
    cum_gpu_ms = 0.0
    for batch in batches:
        accepted.append(batch)
        cum_gpu_ms += batch.cost_ms
        while cum_gpu_ms > batch.deadline_ms:
            worst = max(
                accepted,
                key=lambda b: (b.cost_ms / len(b.members), b.cost_ms, b.deadline_ms),
            )
            accepted.remove(worst)
            cum_gpu_ms -= worst.cost_ms

    return list(accepted[0].members)


def select_fleet_batch(
    candidates: Sequence[FleetCandidate],
    *,
    now_s: float,
    policy: ActionFleetSchedulingPolicy,
    predictor: GpuTimePredictor,
    drop_expired: bool = False,
    dynamic_batching_enabled: bool = False,
    max_batch_size: int = 1,
    batch_delay_s: float = 0.0,
    can_batch: Callable[[int, int], bool] | None = None,
    can_admit: Callable[[list[int], int], bool] | None = None,
    is_batch_full: Callable[[list[int]], bool] | None = None,
) -> FleetDispatchDecision:
    """Select the next action batch ahead of the next control/warmup barrier.

    Invariants:
    - Under ``fifo``, preserves arrival order.
    - Under ``edf``, dispatches by earliest absolute deadline/buffer expiry.
    - Under ``buffer_aware``, runs exact Lawler-Moore weighted batch DP:
      earliest-deadline order when feasible, and exact robot-count-maximizing
      batch selection under overload.
    - Never grows a ``buffer_aware`` batch if the extra GPU time would push
      any feasible member into underrun.
    - Caps batching delay to the tightest selected robot's remaining slack and
      returns the bounded ``hold_wait_s`` for the scheduler event loop.
    """
    if not candidates:
        return FleetDispatchDecision((), (), False)

    expired: list[int] = []
    live: list[FleetCandidate] = []
    for cand in candidates:
        rem_ms = cand.remaining_budget_ms(now_s)
        if drop_expired and math.isfinite(rem_ms):
            if policy == "buffer_aware":
                is_dead = rem_ms < predictor.predict_ms(1, cand.num_inference_steps)
            else:
                is_dead = rem_ms <= 0.0
            if is_dead:
                expired.append(cand.queue_index)
                continue
        live.append(cand)

    if not live:
        return FleetDispatchDecision((), tuple(expired), False)

    if policy == "buffer_aware":
        selected = _select_buffer_aware_members(
            live,
            now_s=now_s,
            predictor=predictor,
            dynamic_batching_enabled=dynamic_batching_enabled,
            max_batch_size=max_batch_size,
            can_batch=can_batch,
            can_admit=can_admit,
            is_batch_full=is_batch_full,
        )
        selected_qidx = [c.queue_index for c in selected]
        head = selected[0]
    else:
        if policy == "fifo":
            ranked = sorted(live, key=lambda c: (c.arrival_s, c.sequence))
        else:
            ranked = sorted(
                live, key=lambda c: (c.effective_deadline_s(), c.arrival_s, c.sequence)
            )
        head = ranked[0]
        selected = [head]
        selected_qidx = [head.queue_index]
        if (
            dynamic_batching_enabled
            and max_batch_size > 1
            and can_batch is not None
            and can_batch(head.queue_index, head.queue_index)
        ):
            for cand in ranked[1:]:
                if len(selected) >= max_batch_size:
                    break
                if is_batch_full is not None and is_batch_full(selected_qidx):
                    break
                if not can_batch(head.queue_index, cand.queue_index):
                    continue
                if can_admit is not None and not can_admit(
                    selected_qidx, cand.queue_index
                ):
                    continue
                selected.append(cand)
                selected_qidx.append(cand.queue_index)

    batch_steps = max(c.num_inference_steps for c in selected)
    pred_gpu_ms = predictor.predict_ms(len(selected), batch_steps)
    head_rem_ms = head.remaining_budget_ms(now_s)
    head_slack_ms = head_rem_ms - pred_gpu_ms if math.isfinite(head_rem_ms) else None

    hold_for_batch = False
    hold_wait_s: float | None = None
    if (
        dynamic_batching_enabled
        and batch_delay_s > 0.0
        and len(selected) < max_batch_size
        and (is_batch_full is None or not is_batch_full(selected_qidx))
        and (can_batch is None or can_batch(head.queue_index, head.queue_index))
    ):
        oldest_wait_s = max(0.0, now_s - min(c.arrival_s for c in selected))
        if oldest_wait_s < batch_delay_s:
            tightest_hold_ms = math.inf
            for cand in selected:
                rem = cand.remaining_budget_ms(now_s)
                if not math.isfinite(rem):
                    continue
                margin_ms = rem - pred_gpu_ms if policy == "buffer_aware" else rem
                tightest_hold_ms = min(tightest_hold_ms, margin_ms)
            remaining_delay_ms = (batch_delay_s - oldest_wait_s) * 1000.0
            # Keep a _MIN_HOLD_MARGIN_MS cushion so OS wakeup jitter cannot expire a held robot.
            safe_hold_ms = min(
                remaining_delay_ms, tightest_hold_ms - _MIN_HOLD_MARGIN_MS
            )
            if safe_hold_ms > 0.0:
                hold_for_batch = True
                hold_wait_s = safe_hold_ms / 1000.0

    if hold_for_batch:
        return FleetDispatchDecision(
            selected_indices=(),
            expired_indices=tuple(expired),
            hold_for_batch=True,
            predicted_gpu_ms=pred_gpu_ms,
            head_slack_ms=head_slack_ms,
            hold_wait_s=hold_wait_s,
        )

    return FleetDispatchDecision(
        selected_indices=tuple(selected_qidx),
        expired_indices=tuple(expired),
        hold_for_batch=False,
        predicted_gpu_ms=pred_gpu_ms,
        head_slack_ms=head_slack_ms,
        hold_wait_s=None,
    )
