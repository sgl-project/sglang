"""PD decode admission cap with a max-wait guard.

A transferred request normally joins the running decode batch at the next
scheduler iteration whenever fewer than ``max_running_requests`` run. Every
extra co-runner raises the per-token cost of every co-runner, while the time a
request waits before it is admitted is not part of its inter-token latency: its
first token is streamed with its first decode output, after admission.

With ``--disaggregation-decode-admission-cap k`` on a PD decode server:

* a waiting request is admitted at once only while fewer than ``k`` unfinished
  requests run, and never past ``max_running_requests``;
* ``--disaggregation-decode-admission-max-wait-ms W`` admits the queue head
  anyway once it has waited ``W`` ms (unset: no guard);
* health-check requests at the head of the queue are never held;
* a request resumed after a retraction is never held: it has already streamed
  tokens, so a wait would add to its inter-token latency. ``front_resumed``
  moves resumed requests to the head of the queue, ahead of new arrivals.

Every rank of a decode engine must admit the same requests. The queue order and
the running set are the same on all ranks, but the guard's clock is not, so the
number of expired head requests is MAX-reduced over the attention TP and
attention CP CPU groups. That reduction runs only while the cap holds a request
back and a guard is set. Server-arg validation refuses the cap under pipeline
parallelism, where a collective at batch selection could deadlock. It also
refuses decode host receive: there the admission loop skips requests still
restoring from host memory, so the number of queue positions the cap allows
would not match the requests admitted.
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence

import torch
import torch.distributed as dist

from sglang.srt.disaggregation.checksum import is_health_check_req
from sglang.srt.managers.scheduler_components.request_list import IndexedReqList

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)

_STATS_LOG_INTERVAL_S = 30.0
# Arbitrary; a request admitted within this long of first being seen was not held.
_HELD_MIN_WAIT_S = 0.002


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _format_ms(seconds: float) -> str:
    return "inf" if math.isinf(seconds) else f"{seconds * 1e3:g}"


class _AdmitCapStats:
    def __init__(self, *, now: float) -> None:
        self.last_log = now
        self._reset()

    def _reset(self) -> None:
        self.admitted = 0
        self.held_admitted = 0
        self.guard_admitted = 0
        self.held_iters = 0
        self.reductions = 0
        self.waits_s: List[float] = []

    def maybe_log(self, *, now: float, k: int, max_wait_s: float, emit: bool) -> None:
        """Every interval, log the stats when ``emit`` is set, then reset them.
        Ranks that do not log still reset, so ``waits_s`` stays bounded."""
        if now - self.last_log < _STATS_LOG_INTERVAL_S:
            return
        self.last_log = now
        if emit and (self.admitted or self.held_iters):
            waits = sorted(self.waits_s)
            logger.info(
                "PD decode admit cap: k=%d max_wait_ms=%s admitted=%d held=%d "
                "guard=%d held_iters=%d reductions=%d wait_ms p50=%.1f p90=%.1f "
                "max=%.1f",
                k,
                _format_ms(max_wait_s),
                self.admitted,
                self.held_admitted,
                self.guard_admitted,
                self.held_iters,
                self.reductions,
                _percentile(waits, 0.5) * 1e3,
                _percentile(waits, 0.9) * 1e3,
                (waits[-1] if waits else 0.0) * 1e3,
            )
        self._reset()


class DecodeAdmitCap:
    def __init__(
        self,
        *,
        k: int,
        max_wait_s: float,
        sync_groups: Sequence[dist.ProcessGroup],
        log_stats: bool,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.k = k
        self.max_wait_s = max_wait_s
        self._sync_groups = list(sync_groups)
        self._log_stats = log_stats
        self._clock = clock
        self._stats = _AdmitCapStats(now=clock())
        # rid -> time the request was first seen in the waiting queue.
        self._waiting_since: Dict[str, float] = {}
        self._observed: Optional[tuple[IndexedReqList, int]] = None
        # Requests the last allowance() let past the cap (guard, health check,
        # or resumed request).
        self._guarded = 0

    def front_resumed(self, waiting_queue: IndexedReqList) -> bool:
        """Move requests resumed after a retraction to the head of
        ``waiting_queue``, keeping the order within each group, so that
        ``allowance`` lets them in ahead of new arrivals. Return whether any
        resumed requests are present."""
        if not any(req.retracted_stain for req in waiting_queue):
            return False
        waiting_queue.reorder(
            [req for req in waiting_queue if req.retracted_stain]
            + [req for req in waiting_queue if not req.retracted_stain]
        )
        return True

    def allowance(
        self,
        *,
        waiting_queue: Sequence[Req] | IndexedReqList,
        running_reqs: Sequence[Req],
        free_slots: int,
    ) -> int:
        """How many requests from the head of ``waiting_queue`` may join this
        iteration; ``free_slots`` is max_running_requests minus the running batch."""
        # First-seen times survive priority sorting. A retraction is marked
        # before rejoining, so only a membership change can add a resumed
        # request. While one is present, each sort may undo its promotion.
        membership = (
            (waiting_queue, waiting_queue.membership_revision)
            if isinstance(waiting_queue, IndexedReqList)
            else None
        )
        refresh = membership is None or membership != self._observed
        if refresh and membership is not None and self.front_resumed(membership[0]):
            membership = None
        now = self._clock()
        if refresh:
            self._waiting_since = {
                req.rid: self._waiting_since.get(req.rid, now) for req in waiting_queue
            }
            self._observed = membership
        num_running = sum(1 for req in running_reqs if not req.finished())
        under_cap = max(0, self.k - num_running)
        self._guarded = 0
        if len(waiting_queue) <= under_cap or free_slots <= under_cap:
            return free_slots

        extra = self._num_exempt_after(
            waiting_queue, start=under_cap, stop=free_slots, now=now
        )
        allowed = min(free_slots, under_cap + extra)
        if allowed < min(len(waiting_queue), free_slots):
            self._stats.held_iters += 1
        self._guarded = allowed - under_cap
        return allowed

    def _num_exempt_after(
        self,
        waiting_queue: Sequence[Req] | IndexedReqList,
        *,
        start: int,
        stop: int,
        now: float,
    ) -> int:
        """Leading requests from ``start`` that skip the cap: health checks,
        resumed requests, or requests past the max wait. Rank-uniform when a
        guard is set."""
        extra = 0
        # Even the slowest rank can admit only the prefix that fits.
        for req in itertools.islice(waiting_queue, start, stop):
            if is_health_check_req(req) or req.retracted_stain:
                extra += 1
            elif now - self._waiting_since[req.rid] >= self.max_wait_s:
                extra += 1
            else:
                break
        if self._sync_groups and not math.isinf(self.max_wait_s):
            flag = torch.tensor([extra], dtype=torch.int32)
            for group in self._sync_groups:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
            extra = int(flag.item())
            self._stats.reductions += 1
        return extra

    def on_admitted(self, admitted: Sequence[Req]) -> None:
        now = self._clock()
        if admitted:
            self._observed = None
        guarded, self._guarded = self._guarded, 0
        for req in admitted:
            since = self._waiting_since.pop(req.rid, None)
            self._stats.admitted += 1
            if since is not None and now - since > _HELD_MIN_WAIT_S:
                self._stats.held_admitted += 1
                self._stats.waits_s.append(now - since)
        self._stats.guard_admitted += guarded
        self._stats.maybe_log(
            now=now, k=self.k, max_wait_s=self.max_wait_s, emit=self._log_stats
        )


def maybe_create_decode_admit_cap(
    *,
    k: int,
    max_wait_ms: Optional[float],
    sync_groups: Sequence[Optional[dist.ProcessGroup]],
    log_stats: bool,
) -> Optional[DecodeAdmitCap]:
    """The decode admission cap; None when it is off (``k`` is 0)."""
    if k <= 0:
        return None
    max_wait_s = math.inf if max_wait_ms is None else max_wait_ms / 1000.0
    cap = DecodeAdmitCap(
        k=k,
        max_wait_s=max_wait_s,
        sync_groups=[
            group
            for group in sync_groups
            if group is not None and dist.get_world_size(group) > 1
        ],
        log_stats=log_stats,
    )
    logger.info(
        "PD decode admit cap on: k=%d, max wait %s ms",
        cap.k,
        _format_ms(cap.max_wait_s),
    )
    return cap
