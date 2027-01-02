from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable, Collection, Optional

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class DecodeWaitBudget:
    """Defer prefill for one decode round once runnable decode requests wait past a budget."""

    def __init__(
        self,
        *,
        max_wait_ms: float,
        tp_rank_in_group: int,
        tp_world_size: int,
        tp_first_rank: int,
        tp_cpu_group,
    ) -> None:
        if max_wait_ms <= 0:
            raise ValueError(f"max_wait_ms must be positive, got {max_wait_ms}")
        self.max_wait_ms = max_wait_ms
        self._tp_rank_in_group = tp_rank_in_group
        self._tp_world_size = tp_world_size
        self._tp_first_rank = tp_first_rank
        self._tp_cpu_group = tp_cpu_group
        self._wait_since: Optional[float] = None
        self._decision = torch.zeros(1, dtype=torch.int32, device="cpu")

    def should_defer_prefill(
        self,
        running_batch: ScheduleBatch,
        last_batch: Optional[ScheduleBatch],
        *,
        get_finishing_reqs: Optional[Callable[[ScheduleBatch], Collection[Req]]] = None,
    ) -> bool:
        if self._tp_rank_in_group == 0:
            runnable = False
            if not running_batch.is_empty() and not running_batch.is_prefill_only:
                finishing_reqs = (
                    set(get_finishing_reqs(running_batch))
                    if get_finishing_reqs is not None
                    else ()
                )
                runnable = any(
                    not req.finished() and req not in finishing_reqs
                    for req in running_batch.reqs
                )
            now = time.monotonic()
            if not runnable:
                self._wait_since = None
            elif self._wait_since is None or (
                last_batch is not None and last_batch.forward_mode.is_decode()
            ):
                self._wait_since = now
            self._decision[0] = int(
                runnable and (now - self._wait_since) * 1000 >= self.max_wait_ms
            )

        # All TP ranks must choose the same forward mode despite clock skew.
        if self._tp_world_size > 1:
            torch.distributed.broadcast(
                self._decision,
                src=self._tp_first_rank,
                group=self._tp_cpu_group,
            )
        return bool(self._decision.item())
