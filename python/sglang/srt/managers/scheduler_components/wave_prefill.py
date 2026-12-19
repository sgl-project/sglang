# SPDX-License-Identifier: Apache-2.0
"""Wave Prefill controller for single-instance time-division PD isolation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence, Set, Tuple

from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_policies.rankers.base import prefill_work

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)


@dataclass
class WavePrefillPlan:
    """Scheduling plan produced by ``WavePrefillController.plan`` for one pass."""

    launch_reqs: List[Req] = field(default_factory=list)
    body_mode: bool = False
    tail_reserve: int = 0


class WavePrefillController:
    """3-state machine for opt-in Wave Prefill (`--wave-prefill-size`).

    - State A (Staging): while ``running_bs == 0``, prefills up to ``W``
      long-prompt requests sequentially up to a page-aligned tail reserve,
      parking each staged request in ``chunked_reqs``.
    - State B (Synchronized Tail Launch): once ``W`` requests are staged — or
      immediately when the waiting queue empties, KV headroom runs low, or
      ``wave_ttft_budget_ms`` would be exceeded — releases all staged tail
      chunks in a single synchronized extend batch so they enter decode
      together.
    - State C (Decode Admission Lock): while ``running_bs > 0`` and no active
      chunked/staged prefill work remains, defers new prefills until the
      current decode wave drains.
    """

    def __init__(
        self,
        *,
        wave_prefill_size: int = 0,
        wave_ttft_budget_ms: float = 0.0,
        chunked_prefill_size: Optional[int] = None,
        page_size: int = 1,
        gpu_id: int = 0,
    ) -> None:
        self.wave_prefill_size = wave_prefill_size
        self.wave_ttft_budget_ms = wave_ttft_budget_ms
        self.chunked_prefill_size = chunked_prefill_size
        self.page_size = page_size
        self.gpu_id = gpu_id

        self.staged_reqs: List[Req] = []
        self.staged_set: Set[Req] = set()
        self._wave_start_time: Optional[float] = None
        self._wave_staged_prefill_tokens: int = 0
        self._pending_aborts: List[Tuple[Req, Optional[FINISH_ABORT]]] = []

    @property
    def enabled(self) -> bool:
        return (
            self.wave_prefill_size > 1
            and self.chunked_prefill_size is not None
            and self.chunked_prefill_size > 0
        )

    @property
    def has_staged(self) -> bool:
        return bool(self.staged_reqs)

    def active_chunked_req(self, chunked_reqs: Iterable[Req]) -> Optional[Req]:
        """Return the active (non-staged) chunked request, or None."""
        if self.staged_set:
            for req in chunked_reqs:
                if req not in self.staged_set:
                    return req
            return None
        return next(iter(chunked_reqs), None)

    def tail_reserve(self) -> int:
        """Per-request tail tokens reserved so ``W`` tails fit in one batch."""
        assert self.chunked_prefill_size is not None and self.wave_prefill_size > 0
        return max(
            self.page_size,
            ((self.chunked_prefill_size // self.wave_prefill_size) // self.page_size)
            * self.page_size,
        )

    def _reset_wave_timing(self) -> None:
        self._wave_start_time = None
        self._wave_staged_prefill_tokens = 0

    def record_body_tokens(self, num_tokens: int) -> None:
        """Accumulate actually computed body-prefill tokens for TTFT estimation."""
        if self._wave_start_time is not None and num_tokens > 0:
            self._wave_staged_prefill_tokens += num_tokens

    def prune_staged(self, chunked_reqs: Iterable[Req]) -> None:
        """Drop any staged request that already left ``chunked_reqs``."""
        if not self.staged_reqs:
            return
        live = set(chunked_reqs)
        self.staged_reqs = [r for r in self.staged_reqs if r in live]
        self.staged_set = set(self.staged_reqs)
        if not self.staged_reqs:
            self._reset_wave_timing()

    def should_hold_prefill(
        self, running_bs: int, active_chunked_req: Optional[Req]
    ) -> bool:
        """State C: defer new prefills while an active wave is decoding."""
        return (
            self.wave_prefill_size > 1
            and running_bs > 0
            and active_chunked_req is None
            and not self.staged_reqs
        )

    def _can_stage_next(
        self,
        wave_tail_reserve: int,
        waiting_queue: Sequence[Req],
        tree_cache: BasePrefixCache,
        avail_kv: int,
    ) -> bool:
        if len(self.staged_reqs) >= self.wave_prefill_size or len(waiting_queue) == 0:
            return False
        nxt = waiting_queue[0]
        nxt_uncached = prefill_work(tree_cache, nxt)
        if nxt_uncached <= wave_tail_reserve * 2:
            return False
        staged_cnt = len(self.staged_reqs)
        need_kv = (
            nxt_uncached
            + staged_cnt * wave_tail_reserve
            + (staged_cnt + 1) * (640 + self.page_size * 2)
            + self.page_size * 16
        )
        if avail_kv < need_kv:
            return False
        if (
            self.wave_ttft_budget_ms > 0
            and staged_cnt > 0
            and self._wave_start_time is not None
        ):
            elapsed_ms = (time.perf_counter() - self._wave_start_time) * 1000.0
            if elapsed_ms >= self.wave_ttft_budget_ms:
                return False
            if self._wave_staged_prefill_tokens > 0 and elapsed_ms > 0.0:
                projected_ms = elapsed_ms * (
                    1.0 + nxt_uncached / self._wave_staged_prefill_tokens
                )
                if projected_ms > self.wave_ttft_budget_ms:
                    return False
        return True

    def plan(
        self,
        *,
        running_bs: int,
        chunked_reqs: Iterable[Req],
        waiting_queue: Sequence[Req],
        tree_cache: BasePrefixCache,
        avail_kv: int,
    ) -> WavePrefillPlan:
        """Compute the Wave Prefill action for the current prefill pass."""
        if not self.enabled or running_bs != 0:
            return WavePrefillPlan()

        wave_tail_reserve = self.tail_reserve()
        cur_chunk = self.active_chunked_req(chunked_reqs)
        if cur_chunk is not None:
            cur_rem = len(cur_chunk.full_untruncated_fill_ids) - cur_chunk.prefix_len
            if cur_rem <= wave_tail_reserve:
                self.staged_reqs.append(cur_chunk)
                self.staged_set.add(cur_chunk)

        if self.active_chunked_req(chunked_reqs) is not None:
            return WavePrefillPlan(body_mode=True, tail_reserve=wave_tail_reserve)

        if self._can_stage_next(wave_tail_reserve, waiting_queue, tree_cache, avail_kv):
            if self._wave_start_time is None:
                self._wave_start_time = time.perf_counter()
            return WavePrefillPlan(body_mode=True, tail_reserve=wave_tail_reserve)

        if self.staged_reqs:
            launch_reqs = list(self.staged_reqs)
            if len(launch_reqs) > 1 and self.gpu_id == 0:
                logger.info(
                    "WavePrefill launching synchronized tail batch of %d reqs "
                    "(avail_kv=%d, tail_reserve=%d)",
                    len(launch_reqs),
                    avail_kv,
                    wave_tail_reserve,
                )
            self.staged_reqs.clear()
            self.staged_set.clear()
            self._reset_wave_timing()
            return WavePrefillPlan(
                launch_reqs=launch_reqs,
                body_mode=False,
                tail_reserve=wave_tail_reserve,
            )

        self._reset_wave_timing()
        return WavePrefillPlan(body_mode=False, tail_reserve=wave_tail_reserve)

    def restore_unlaunched(self, remaining: List[Req]) -> None:
        """Re-stage tail requests that did not fit into this launch pass."""
        self.staged_reqs = list(remaining)
        self.staged_set = set(remaining)

    def queue_aborts(self, recv_req: AbortReq) -> None:
        """Record abort requests matching any currently staged wave request."""
        if not self.staged_reqs:
            return
        for wreq in list(self.staged_reqs):
            if recv_req.matches(wreq.rid):
                reason = None
                if recv_req.rid == wreq.rid and recv_req.finished_reason:
                    reason = FINISH_ABORT(
                        message=recv_req.finished_reason.get("message"),
                        status_code=recv_req.finished_reason.get("status_code"),
                    )
                self._pending_aborts.append((wreq, reason))

    def pop_ready_aborts(
        self, chunked_reqs: Iterable[Req]
    ) -> List[Tuple[Req, Optional[FINISH_ABORT]]]:
        """Return staged requests ready to abort and remove them from staging."""
        if not self._pending_aborts:
            return []
        live = set(chunked_reqs)
        ready: List[Tuple[Req, Optional[FINISH_ABORT]]] = []
        remaining: List[Tuple[Req, Optional[FINISH_ABORT]]] = []
        for wreq, abort_reason in self._pending_aborts:
            if wreq.pp_linker_verdict_pending:
                remaining.append((wreq, abort_reason))
                continue
            if wreq in self.staged_set and wreq in live:
                self.staged_set.discard(wreq)
                self.staged_reqs = [r for r in self.staged_reqs if r is not wreq]
                ready.append((wreq, abort_reason))
        self._pending_aborts = remaining
        if not self.staged_reqs:
            self._reset_wave_timing()
        return ready

    def take_staged_for_retract(self) -> List[Req]:
        """Drain and return unfinished staged requests for pause retraction."""
        if not self.staged_reqs:
            return []
        reqs = [r for r in self.staged_reqs if not r.finished()]
        self.staged_reqs.clear()
        self.staged_set.clear()
        self._reset_wave_timing()
        return reqs
