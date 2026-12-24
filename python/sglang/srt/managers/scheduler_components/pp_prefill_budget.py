"""Opt-in PP producer step sizing, adapted from ROCm/ATOM PR #3827.

The SGLang PP stages replay the same scheduling decisions. Only use queue
metadata and pipeline slots they already share, never local transfer timings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder


@dataclass
class PPPrefillBudget:
    small: int
    full: int
    threshold: int
    direct_linker: bool
    # The step size of the admission pass in progress.
    step: int = 0

    @classmethod
    def create(
        cls,
        tokens: int,
        *,
        producer: bool,
        pp_size: int,
        page_size: int,
        chunk_size: int | None,
        max_prefill_tokens: int,
        dynamic: bool,
        mixed: bool,
        direct_linker: bool,
    ) -> PPPrefillBudget | None:
        if (
            tokens <= 0
            or not producer
            or pp_size <= 1
            or not chunk_size
            or dynamic
            or mixed
        ):
            return None
        small = max(page_size, tokens // page_size * page_size)
        full = min(chunk_size, max_prefill_tokens)
        if small >= full or full % page_size:
            return None
        return cls(small, full, (pp_size + 2) * full, direct_linker)

    def _prefix(self, req: Req, *, matched: bool) -> int:
        if self.direct_linker:
            # PP0 publishes this value *after* applying the draft checkpoint
            # cap. Its earlier local match can be larger than what PP1..3 see.
            # Never substitute a second match, even on a zero or missing hit.
            return req.external_cache_hit_length or 0
        if matched:
            return req.prefix_len + req.host_hit_length
        return req.num_matched_prefix_tokens

    def start_pass(self, scheduler: Scheduler, running_bs: int) -> int:
        self.step = self._choose(scheduler, running_bs)
        return self.step

    def _choose(self, scheduler: Scheduler, running_bs: int) -> int:
        """Count unfinished extends and queued uncached work, capped at six
        full steps for PP4. The async depth adds slots, not pipeline stages.
        """
        if running_bs:
            return self.small
        pending = 0
        partial = scheduler.chunked_req
        if partial is not None:
            total = len(partial.full_untruncated_fill_ids)
            if total > self.full:
                return self.small
            pending += max(0, total - partial.prefix_len)
        # PP retires a slot by assigning its batch to last_mbs, then replaces
        # mbs on the next tick. The old object must not count a second time.
        pending += sum(
            batch.extend_num_tokens or 0
            for batch, done in zip(scheduler.mbs, scheduler.last_mbs)
            if batch is not None and batch is not done
        )
        if pending >= self.threshold:
            return self.full
        for req in scheduler.waiting_queue:
            pending += max(
                1,
                len(req.origin_input_ids)
                + len(req.output_ids)
                - self._prefix(req, matched=False),
            )
            if pending >= self.threshold:
                return self.full
        return self.small

    def adjust(self, adder: PrefillAdder, req: Req) -> bool:
        """Refine the step after the actual prefix match, preserving previous
        admissions and their page rounding. Only compute budgets change. False when
        the admitted rows already exhaust the step.
        """
        if (
            req.bidir_prefix_len >= 0
            or req.multimodal_inputs is not None
            or req.input_embeds is not None
        ):
            target = self.full
        elif (
            len(req.full_untruncated_fill_ids) - self._prefix(req, matched=True)
            > self.full
        ):
            target = self.small
        else:
            target = self.step
        adder.rem_chunk_tokens += target - self.step
        adder.rem_input_tokens += target - self.step
        self.step = target
        return adder.rem_chunk_tokens > 0
