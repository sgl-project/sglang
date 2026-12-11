# Copyright 2023-2024 SGLang Team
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

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import Protocol, TypeVar, cast

from sglang.srt.utils.nvtx_utils import (
    NVTX_SCHEDULER_ENABLED,
    profile_range,
    scheduler_nvtx_method,
)

SCHEDULER_STAGE_OTHER = "other"
SCHEDULER_STAGE_RECV_REQUESTS = "recv_requests"
SCHEDULER_STAGE_PROCESS_REQUESTS = "process_input_requests"
SCHEDULER_STAGE_GET_NEXT_BATCH = "get_next_batch_to_run"
SCHEDULER_STAGE_PROCESS_QUEUE = "process_queue"
SCHEDULER_STAGE_RUN_BATCH = "run_batch"
SCHEDULER_STAGE_PROCESS_BATCH_RESULT = "process_batch_result"
SCHEDULER_STAGE_SANITY_CHECK_CACHE = "sanity_check_cache"
SCHEDULER_STAGE_WAIT_FORWARD = "wait_forward"
SCHEDULER_STAGE_WAIT_BEFORE_LAUNCH = "wait_before_launch"
SCHEDULER_STAGE_IDLE = "idle"

SCHEDULER_STAGE_CATEGORIES = (
    SCHEDULER_STAGE_OTHER,
    SCHEDULER_STAGE_RECV_REQUESTS,
    SCHEDULER_STAGE_PROCESS_REQUESTS,
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_PROCESS_QUEUE,
    SCHEDULER_STAGE_RUN_BATCH,
    SCHEDULER_STAGE_PROCESS_BATCH_RESULT,
    SCHEDULER_STAGE_SANITY_CHECK_CACHE,
    SCHEDULER_STAGE_WAIT_FORWARD,
    SCHEDULER_STAGE_WAIT_BEFORE_LAUNCH,
    SCHEDULER_STAGE_IDLE,
)
_SCHEDULER_STAGE_CATEGORY_SET = frozenset(SCHEDULER_STAGE_CATEGORIES)

# What the loop is doing while it has work, coarser than the stages: its own
# host work, or blocked in one of the two wait stages.
SCHEDULER_STATE_HOST = "host"
SCHEDULER_WAIT_STAGES = (
    SCHEDULER_STAGE_WAIT_FORWARD,
    SCHEDULER_STAGE_WAIT_BEFORE_LAUNCH,
)
SCHEDULER_STATES = (SCHEDULER_STATE_HOST, *SCHEDULER_WAIT_STAGES)

FORWARD_OVERLAP_FULL = "full"
FORWARD_OVERLAP_PARTIAL = "partial"
FORWARD_OVERLAP_NONE = "none"
FORWARD_OVERLAP_CATEGORIES = (
    FORWARD_OVERLAP_FULL,
    FORWARD_OVERLAP_PARTIAL,
    FORWARD_OVERLAP_NONE,
)


@dataclass(slots=True)
class SchedulerStageMetricsRecorder:
    """Accumulate mutually exclusive scheduler wall time by stage.

    Nested stages temporarily replace their parent, and uncategorized time is
    assigned to ``other``. Summing all categories therefore recovers elapsed
    scheduler-loop wall time. Active torch profilers receive matching
    ``scheduler.<stage>`` ranges without requiring Python stacks.

    The two wait stages are the time the loop is blocked in ``wait_forward()``.
    ``wait_before_launch`` is a wait the next launch comes after, so that launch
    does not overlap the forward being waited on: a value of the previous forward
    that the launch reads, or a result processed early. ``wait_forward`` is every
    other wait on a forward's results.

    Forward overlap is sampled at each exclusive span's endpoints: ``full`` when
    both observe active forward, ``partial`` when only one does, ``none`` otherwise
    (including unavailable timing). ``full`` can span a GPU gap, and ``none`` can
    span an entire forward; these labels do not measure overlapped/exposed seconds.
    """

    enabled: bool
    query_forward_active: Callable[[], bool] | None = None
    _current_stage: str = SCHEDULER_STAGE_OTHER
    _trace_stage: str | None = None
    _last_wall_ns: int | None = None
    _last_forward_active: bool = False
    _waits_before_launch: bool = False
    _wall_ns: dict[tuple[str, str], int] = field(
        default_factory=lambda: defaultdict(int)
    )

    def start(self, wall_ns: int) -> None:
        if not self.enabled:
            return
        self._current_stage = SCHEDULER_STAGE_OTHER
        self._last_wall_ns = wall_ns
        self._last_forward_active = (
            self.query_forward_active() if self.query_forward_active else False
        )
        self._wall_ns.clear()

    def enter(self, stage: str) -> str | None:
        if (
            not self.enabled
            or self._last_wall_ns is None
            or self._current_stage == stage
        ):
            return None
        self._sample(time.monotonic_ns())
        previous_stage = self._current_stage
        self._current_stage = stage
        return previous_stage

    def exit(self, previous_stage: str | None) -> None:
        if previous_stage is None:
            return
        self._sample(time.monotonic_ns())
        self._current_stage = previous_stage

    @contextmanager
    def record(self, stage: str) -> Iterator[None]:
        if stage not in _SCHEDULER_STAGE_CATEGORY_SET:
            raise ValueError(f"Unknown scheduler stage: {stage}")
        previous_stage = self.enter(stage)
        previous_trace_stage = self._trace_stage
        trace_stage_changed = previous_trace_stage != stage
        if trace_stage_changed:
            self._trace_stage = stage
        try:
            if trace_stage_changed:
                with profile_range(
                    f"scheduler.{stage}", nvtx_enabled=NVTX_SCHEDULER_ENABLED
                ):
                    yield
            else:
                yield
        finally:
            if trace_stage_changed:
                self._trace_stage = previous_trace_stage
            self.exit(previous_stage)

    def drain(self, wall_ns: int) -> dict[tuple[str, str], int]:
        if not self.enabled or self._last_wall_ns is None:
            return {}
        self._sample(wall_ns)
        wall_ns_by_stage = dict(self._wall_ns)
        self._wall_ns.clear()
        return wall_ns_by_stage

    def _sample(self, wall_ns: int) -> None:
        assert self._last_wall_ns is not None
        forward_active = (
            self.query_forward_active() if self.query_forward_active else False
        )
        if self._last_forward_active and forward_active:
            overlap = FORWARD_OVERLAP_FULL
        elif self._last_forward_active or forward_active:
            overlap = FORWARD_OVERLAP_PARTIAL
        else:
            overlap = FORWARD_OVERLAP_NONE
        # CRIU restore without a time namespace can move the monotonic clock
        # backwards. Drop that span so drained totals stay non-negative.
        if wall_ns >= self._last_wall_ns:
            self._wall_ns[self._current_stage, overlap] += wall_ns - self._last_wall_ns
        self._last_wall_ns = wall_ns
        self._last_forward_active = forward_active


class _Synchronizable(Protocol):
    def synchronize(self) -> None: ...


def wait_forward(
    recorder: SchedulerStageMetricsRecorder | None,
    event_or_stream: _Synchronizable | None,
    before_launch: bool = False,
) -> None:
    """Block on an event or stream that a launched forward completes.

    ``before_launch``, or an enclosing ``waits_before_launch()``, marks a wait
    the next launch comes after.
    """
    if event_or_stream is None:
        return
    if recorder is None:
        event_or_stream.synchronize()
        return
    stage = (
        SCHEDULER_STAGE_WAIT_BEFORE_LAUNCH
        if before_launch or recorder._waits_before_launch
        else SCHEDULER_STAGE_WAIT_FORWARD
    )
    with recorder.record(stage):
        event_or_stream.synchronize()


@contextmanager
def waits_before_launch(
    recorder: SchedulerStageMetricsRecorder | None,
) -> Iterator[None]:
    """Mark the waits inside as ones the next launch comes after."""
    if recorder is None:
        yield
        return
    previous = recorder._waits_before_launch
    recorder._waits_before_launch = True
    try:
        yield
    finally:
        recorder._waits_before_launch = previous


_F = TypeVar("_F", bound=Callable)


def scheduler_stage_method(stage: str) -> Callable[[_F], _F]:
    if stage not in _SCHEDULER_STAGE_CATEGORY_SET:
        raise ValueError(f"Unknown scheduler stage: {stage}")
    trace_name = f"scheduler.{stage}"

    def decorator(func: _F) -> _F:
        profiled_func = scheduler_nvtx_method(trace_name)(func)

        @wraps(func)
        def wrapper(self, *args, **kwargs):
            recorder = self.scheduler_stage_metrics
            if recorder is None:
                return profiled_func(self, *args, **kwargs)

            previous_stage = recorder.enter(stage)
            previous_trace_stage = recorder._trace_stage
            trace_stage_changed = previous_trace_stage != stage
            if trace_stage_changed:
                recorder._trace_stage = stage
            try:
                return profiled_func(self, *args, **kwargs)
            finally:
                if trace_stage_changed:
                    recorder._trace_stage = previous_trace_stage
                recorder.exit(previous_stage)

        return cast(_F, wrapper)

    return decorator
