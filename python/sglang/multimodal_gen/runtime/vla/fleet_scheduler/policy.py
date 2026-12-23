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


def _priority_key(
    cand: FleetCandidate,
    *,
    policy: ActionFleetSchedulingPolicy,
    now_s: float,
    predictor: GpuTimePredictor,
) -> tuple[int, float, float, int]:
    if policy == "fifo":
        return (0, 0.0, cand.arrival_s, cand.sequence)
    if policy == "edf":
        return (0, cand.effective_deadline_s(), cand.arrival_s, cand.sequence)
    # buffer_aware: feasibility-partitioned least slack first.
    # Partition feasible requests (slack >= 0, can still finish before buffer
    # underrun) ahead of already-unfeasible ones (slack < 0) so a doomed heavy
    # request never causes a domino underrun cascade for salvageable robots.
    rem_ms = cand.remaining_budget_ms(now_s)
    if not math.isfinite(rem_ms):
        return (1, math.inf, cand.arrival_s, cand.sequence)
    pred_ms = predictor.predict_ms(1, cand.num_inference_steps)
    slack_ms = rem_ms - pred_ms
    if slack_ms >= 0.0:
        return (0, slack_ms, cand.arrival_s, cand.sequence)
    # Already-unfeasible robots run after salvageable ones, ordered by least
    # tardiness (largest slack / smallest overshoot) to minimize recovery delay.
    return (2, -slack_ms, cand.arrival_s, cand.sequence)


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
    - Under ``buffer_aware``, dispatches by least slack
      ``remaining_budget_ms(now) - predicted_gpu_time_ms(1, steps)``.
    - When batching candidates with the head, never expands a batch if the
      extra GPU time would push a feasible head robot into negative slack.
    - Never holds a batch for ``batch_delay_s`` past the head robot's remaining
      slack (or deadline under ``edf``).
    """
    if not candidates:
        return FleetDispatchDecision((), (), False)

    expired: list[int] = []
    live: list[FleetCandidate] = []
    for cand in candidates:
        rem_ms = cand.remaining_budget_ms(now_s)
        if drop_expired and math.isfinite(rem_ms):
            if policy == "buffer_aware":
                min_gpu_ms = predictor.predict_ms(1, cand.num_inference_steps)
                is_dead = rem_ms < min_gpu_ms
            else:
                is_dead = rem_ms <= 0.0
            if is_dead:
                expired.append(cand.queue_index)
                continue
        live.append(cand)

    if not live:
        return FleetDispatchDecision((), tuple(expired), False)

    ranked = sorted(
        live,
        key=lambda c: _priority_key(c, policy=policy, now_s=now_s, predictor=predictor),
    )
    head = ranked[0]
    selected: list[FleetCandidate] = [head]
    selected_qidx: list[int] = [head.queue_index]
    head_rem_ms = head.remaining_budget_ms(now_s)
    head_single_gpu_ms = predictor.predict_ms(1, head.num_inference_steps)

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
            if can_admit is not None and not can_admit(selected_qidx, cand.queue_index):
                continue
            # Under buffer_aware, do not let batch growth push a feasible head
            # or feasible candidate into underrun when a smaller batch finishes in time.
            if policy == "buffer_aware":
                next_steps = max(c.num_inference_steps for c in selected + [cand])
                next_gpu_ms = predictor.predict_ms(len(selected) + 1, next_steps)
                if (
                    math.isfinite(head_rem_ms)
                    and head_rem_ms >= head_single_gpu_ms
                    and head_rem_ms - next_gpu_ms < 0.0
                ):
                    continue
                cand_rem_ms = cand.remaining_budget_ms(now_s)
                cand_single_gpu_ms = predictor.predict_ms(1, cand.num_inference_steps)
                if (
                    math.isfinite(cand_rem_ms)
                    and cand_rem_ms >= cand_single_gpu_ms
                    and cand_rem_ms - next_gpu_ms < 0.0
                ):
                    continue
            selected.append(cand)
            selected_qidx.append(cand.queue_index)

    batch_steps = max(c.num_inference_steps for c in selected)
    pred_gpu_ms = predictor.predict_ms(len(selected), batch_steps)
    head_slack_ms = head_rem_ms - pred_gpu_ms if math.isfinite(head_rem_ms) else None

    hold_for_batch = False
    if (
        dynamic_batching_enabled
        and batch_delay_s > 0.0
        and len(selected) < max_batch_size
        and (is_batch_full is None or not is_batch_full(selected_qidx))
        and (can_batch is None or can_batch(head.queue_index, head.queue_index))
    ):
        oldest_wait_s = max(0.0, now_s - min(c.arrival_s for c in selected))
        if oldest_wait_s < batch_delay_s:
            # Never hold past the tightest feasible robot's remaining slack.
            tightest_hold_ms = math.inf
            for cand in selected:
                rem = cand.remaining_budget_ms(now_s)
                if not math.isfinite(rem):
                    continue
                margin_ms = rem - pred_gpu_ms if policy == "buffer_aware" else rem
                tightest_hold_ms = min(tightest_hold_ms, margin_ms)
            remaining_delay_ms = (batch_delay_s - oldest_wait_s) * 1000.0
            if tightest_hold_ms > remaining_delay_ms:
                hold_for_batch = True

    if hold_for_batch:
        return FleetDispatchDecision(
            selected_indices=(),
            expired_indices=tuple(expired),
            hold_for_batch=True,
            predicted_gpu_ms=pred_gpu_ms,
            head_slack_ms=head_slack_ms,
        )

    return FleetDispatchDecision(
        selected_indices=tuple(selected_qidx),
        expired_indices=tuple(expired),
        hold_for_batch=False,
        predicted_gpu_ms=pred_gpu_ms,
        head_slack_ms=head_slack_ms,
    )
