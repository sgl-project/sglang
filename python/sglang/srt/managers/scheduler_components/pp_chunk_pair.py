"""Bounded PP suspension: two independent requests, one partial row per batch."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder


class PPChunkPair:
    """Allow a shorter prompt to interrupt a long continuation once per turn.

    The scheduler's CHUNKED list owns both rows. The front is resumed, and
    a second row, if present, is already checkpointed. Never rotate while a
    load verdict can still invalidate a checkpoint. No stage-local clocks or
    cache probes participate in this decision.
    """

    def __init__(self):
        self.resume_next = False
        self.interruptions = 0
        self.pending_abort = None

    @staticmethod
    def _plain(req: Req) -> bool:
        return (
            req.session is None
            and req.bidir_prefix_len < 0
            and req.multimodal_inputs is None
            and req.input_embeds is None
            and req.beam_group is None
            and not req.output_ids
            and not req.return_logprob
            and not req.is_dllm()
        )

    def prepare(
        self, scheduler: Scheduler, adder: PrefillAdder, available: int
    ) -> Req | None:
        if len(scheduler.chunked_reqs) == 2:
            parked = scheduler.chunked_reqs[1]
            adder.add_chunked_req(parked, 0, scheduler.truncation_align_size)
            return None
        if available <= 0:
            return None
        budget = adder.chunk_budget(scheduler.chunked_req)
        # Even if the new candidate lost its prefix or ran out of memory
        # during admission, the original always gets the next opportunity.
        if self.resume_next:
            self.resume_next = False
            return None
        if budget <= 0 or not scheduler.waiting_queue:
            return None
        current = scheduler.chunked_req
        head = scheduler.waiting_queue[0]
        if (
            current.pp_linker_verdict_pending
            or current.extend_end != current.prefix_len
            or not current.pending_bootstrap
            or not head.pending_bootstrap
            or not self._plain(current)
            or not self._plain(head)
        ):
            return None
        # PP0 publishes this cache boundary after the draft checkpoint cap.
        # The existing SPF reservation already handles requests <= one step.
        work = len(head.origin_input_ids) - (head.external_cache_hit_length or 0)
        remaining = len(current.full_untruncated_fill_ids) - current.prefix_len
        if not budget < work <= min(4 * budget, remaining // 2):
            return None
        rank = scheduler.schedule_planner.ranker.prefill_rank
        processed = scheduler.processed_tokens_counter
        if rank(head, work, processed) >= rank(current, remaining, processed):
            return None
        self.resume_next = True
        return head

    @staticmethod
    def may_interrupt(req: Req, budget: int) -> bool:
        # Re-check the actual match. A stale L3 hit must not turn a bounded
        # interruption into a second very long prompt.
        extend = (
            len(req.full_untruncated_fill_ids) - req.prefix_len - req.host_hit_length
        )
        promised = len(req.origin_input_ids) - (req.external_cache_hit_length or 0)
        return 0 < extend <= min(promised, 4 * budget)
