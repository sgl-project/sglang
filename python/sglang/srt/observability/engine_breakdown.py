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

from collections import deque
from typing import Deque, Dict, Optional, Tuple

# A timed forward runs on the device.
BREAKDOWN_FORWARD = "forward"
# The engine has no work (the scheduler idle latch).
BREAKDOWN_IDLE = "idle"
# Prefill work waits and no forward is in flight.
BREAKDOWN_RESUME = "resume_from_idle"
# No prefill work waits and no forward is in flight, but the engine is not idle.
BREAKDOWN_WRAPUP = "wrapup_before_idle"
# A forward is in flight, outside its timed device time.
BREAKDOWN_OTHER = "other"

BREAKDOWN_CATEGORIES = (
    BREAKDOWN_FORWARD,
    BREAKDOWN_IDLE,
    BREAKDOWN_RESUME,
    BREAKDOWN_WRAPUP,
    BREAKDOWN_OTHER,
)


class EngineBreakdownClock:
    """Split an engine's wall time into breakdown categories that add up to it, with each timed forward taking the host time it covers."""

    def __init__(self, now_ns: int, is_idle: bool) -> None:
        # Host category to resume when the idle latch turns off.
        self._host_category = BREAKDOWN_WRAPUP
        self.restart(now_ns, is_idle)

    def restart(self, now_ns: int, is_idle: bool) -> None:
        """Drop unsettled time and start accounting at ``now_ns`` in the last marked host category."""
        self._idle = is_idle
        # Wall time before this is settled.
        self._settled_ns = now_ns
        # Category changes since the settled time, as (start_ns, category).
        self._segments: Deque[Tuple[int, str]] = deque(
            [(now_ns, BREAKDOWN_IDLE if is_idle else self._host_category)]
        )
        # Placed forwards [start_ns, end_ns) not fully settled, in time order.
        self._forwards: Deque[Tuple[int, int]] = deque()
        self._last_forward_end_ns = now_ns

    def mark(self, category: str, at_ns: int) -> None:
        """Set the host category from ``at_ns``; an earlier time takes effect from the last change."""
        self._host_category = category
        if not self._idle:
            self._change(category, at_ns)

    def set_idle(self, is_idle: bool, at_ns: int) -> None:
        """Follow the engine's idle latch from ``at_ns``, which can precede later marks."""
        if is_idle == self._idle:
            return
        self._idle = is_idle
        if is_idle:
            # Idle takes the unsettled host time from at_ns on.
            while len(self._segments) > 1 and self._segments[-1][0] >= at_ns:
                self._segments.pop()
        self._change(BREAKDOWN_IDLE if is_idle else self._host_category, at_ns)

    def _change(self, category: str, at_ns: int) -> None:
        start, current = self._segments[-1]
        if category == current:
            return
        if at_ns <= start:
            self._segments[-1] = (start, category)
        else:
            self._segments.append((at_ns, category))

    def place_forward(self, record_ns: int, duration_ns: int) -> None:
        """Place a forward of ``duration_ns`` at its record time, or right after the previous forward."""
        start = max(record_ns, self._last_forward_end_ns)
        self._last_forward_end_ns = start + duration_ns
        self._forwards.append((start, self._last_forward_end_ns))

    def drain(self, now_ns: int, pending_record_ns: Optional[int]) -> Dict[str, int]:
        """Settle the time no unplaced forward can claim; return it by category."""
        horizon_ns = now_ns
        if pending_record_ns is not None:
            horizon_ns = min(horizon_ns, pending_record_ns)
        settled = dict.fromkeys(BREAKDOWN_CATEGORIES, 0)
        if horizon_ns <= self._settled_ns:
            return settled
        # Lists index in constant time; the queues are trimmed below.
        segments, forwards = list(self._segments), list(self._forwards)
        first_forward = 0
        last_index = 0
        for index, (start, category) in enumerate(segments):
            if start >= horizon_ns:
                break
            last_index = index
            end = segments[index + 1][0] if index + 1 < len(segments) else horizon_ns
            begin, end = max(start, self._settled_ns), min(end, horizon_ns)
            if end <= begin:
                continue
            covered = 0
            for forward in range(first_forward, len(forwards)):
                forward_start, forward_end = forwards[forward]
                if forward_start >= end:
                    break
                covered += max(0, min(end, forward_end) - max(begin, forward_start))
                if forward_end <= end:
                    first_forward = forward + 1
            settled[BREAKDOWN_FORWARD] += covered
            settled[category] += end - begin - covered
        for _ in range(last_index):
            self._segments.popleft()
        while self._forwards and self._forwards[0][1] <= horizon_ns:
            self._forwards.popleft()
        self._settled_ns = horizon_ns
        return settled
