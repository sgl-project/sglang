"""Liftoff selects a group for one prefill pass, then backfills spare capacity."""

from __future__ import annotations

import math
import sys
import time
from typing import TYPE_CHECKING, Iterable, List, Optional, Set

import msgspec

from sglang.srt.managers.schedule_policies.rankers.base import (
    BaseRanker,
    QueueMatch,
    prefill_work,
)
from sglang.srt.runtime_context import get_schedule
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class LiftoffPass(msgspec.Struct):
    """Pass-local limits and the two boundaries in the reordered queue."""

    step: int
    token_budget: int
    request_limit: int
    page_size: int
    continuation_rid: Optional[str] = None
    group: Optional[GroupCoordinator] = None
    selected: int = 0
    eligible: int = 0

    def candidates(self, waiting: Iterable[Req], admitted: List[Req]):
        # A skipped group member ends the pass. Leave all rejection cleanup
        # and handling of unschedulable requests to the shared admission loop.
        for index, req in enumerate(waiting):
            if index >= self.eligible:
                return
            yield req
            if index < self.selected and (not admitted or admitted[-1] is not req):
                return

    def can_chunk(self, admitted_count: int) -> bool:
        # An empty batch must be able to start its first request even if a
        # tighter KV limit or a refreshed prefix changes the predicted fit.
        return self.continuation_rid is None and (
            admitted_count == 0 or admitted_count >= self.selected
        )

    def validate_admission(self, admitted: List[Req]) -> None:
        if self.group is None or self.group.world_size == 1:
            return
        shape = tuple((r.rid, r.prefix_len, r.extend_len) for r in admitted)
        shapes = self.group.all_gather_object(shape)
        if any(other != shape for other in shapes):
            raise RuntimeError(f"Liftoff TP admission mismatch: {shapes!r}")


def _arrival(req: Req) -> float:
    return req.time_stats.wait_queue_entry_time or math.inf


class LiftoffRanker(BaseRanker):
    # The oldest request leads its shared prefix, including after promotion.
    match_plan = QueueMatch(leader_key=_arrival)

    def __init__(
        self,
        tree_cache: BasePrefixCache,
        tps: float,
        order: str,
        wait_steps: Optional[int],
        wait_seconds: Optional[float],
    ):
        if tree_cache.disable:
            raise ValueError("Liftoff requires prefix caching")
        if not math.isfinite(tps) or tps <= 0:
            raise ValueError("liftoff_profiled_prefill_tps must be positive and finite")
        if order not in ("spf", "fcfs"):
            raise ValueError("liftoff_group_order must be spf or fcfs")
        if wait_steps is not None and wait_steps <= 0:
            raise ValueError("prefill_hard_max_wait_steps must be positive")
        if wait_seconds is not None and (
            not math.isfinite(wait_seconds) or wait_seconds <= 0
        ):
            raise ValueError(
                "prefill_hard_max_wait_seconds must be positive and finite"
            )
        self.tree_cache = tree_cache
        self.tps = tps
        self.order = order
        self.wait_steps = wait_steps
        self.wait_seconds = wait_seconds

    def _select(self, ordered, current: LiftoffPass) -> tuple[int, int]:
        # Minimize N * service_time - cleared_wait. Total waiting time is a
        # constant across groups. Strict comparison breaks ties by queue order.
        best_cost = math.inf
        best = (0, 0)
        start = 0
        while start < len(ordered):
            end = start
            work = charge = 0
            wait = 0.0
            while end < len(ordered):
                _, tokens, seconds = ordered[end]
                size = ceil_align(tokens, current.page_size)
                if end > start and (
                    charge + size > current.token_budget
                    or end - start >= current.request_limit
                ):
                    break
                charge += size
                work += tokens
                wait += seconds
                end += 1
            cost = len(ordered) * work / self.tps - wait
            if cost < best_cost:
                best_cost = cost
                best = (start, end)
            start = end
        return best

    def _order(self, waiting, deferred, current, now):
        aged, normal, tail = [], [], []
        for req in waiting:
            if req.rid in deferred:
                tail.append(req)
                continue
            waited = max(0.0, now - _arrival(req))
            step = req.prefill_queue_arrival_step
            if (
                self.wait_steps is not None
                and step is not None
                and current.step - step >= self.wait_steps
            ) or (self.wait_seconds is not None and waited >= self.wait_seconds):
                aged.append(req)
            else:
                normal.append((req, prefill_work(self.tree_cache, req), waited))

        aged.sort(key=_arrival)
        if self.order == "spf":
            normal.sort(key=lambda item: (item[1], _arrival(item[0])))
        else:
            normal.sort(key=lambda item: _arrival(item[0]))

        current.eligible = len(aged) + len(normal)
        if current.continuation_rid is not None:
            current.selected = 0
        elif aged:
            current.selected = 1
        else:
            start, end = self._select(normal, current)
            current.selected = end - start
            normal[:end] = normal[start:end] + normal[:start]
        waiting[:] = aged + [req for req, _, _ in normal] + tail

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        current: Optional[LiftoffPass] = None,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        if current is None:
            # Standalone ranking has no running batch or resumed chunk.
            cfg = get_schedule()
            limits = [
                x
                for x in (cfg.max_prefill_tokens, cfg.chunked_prefill_size)
                if x and x > 0
            ]
            current = LiftoffPass(
                step=0,
                token_budget=min(limits, default=sys.maxsize),
                request_limit=cfg.prefill_max_requests or len(waiting_queue),
                page_size=cfg.page_size or 1,
            )
        group = current.group
        if group is None or group.world_size == 1:
            self._order(
                waiting_queue, temporary_deprioritized, current, time.perf_counter()
            )
            return

        # Only the leader consults wall time. Use the TP group sharing this
        # DP queue, since other attention-DP ranks can see unrelated requests.
        plan = None
        if group.rank_in_group == 0:
            try:
                self._order(
                    waiting_queue, temporary_deprioritized, current, time.perf_counter()
                )
                plan = (
                    tuple(r.rid for r in waiting_queue),
                    current.selected,
                    current.eligible,
                    current.continuation_rid,
                )
            except Exception as exc:
                # The peers are waiting for this broadcast even on failure.
                plan = f"{type(exc).__name__}: {exc}"
        plan = group.broadcast_object(plan, src=0)
        if isinstance(plan, str):
            raise RuntimeError(f"Liftoff TP ranking failed: {plan}")
        rids, current.selected, current.eligible, continuation = plan
        local = {req.rid: req for req in waiting_queue}
        valid = (
            len(local) == len(waiting_queue) == len(rids)
            and local.keys() == set(rids)
            and continuation == current.continuation_rid
        )
        if not all(group.all_gather_object(valid)):
            raise RuntimeError("Liftoff TP queue or continuation mismatch")
        waiting_queue[:] = [local[rid] for rid in rids]
