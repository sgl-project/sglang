from __future__ import annotations

import logging
from http import HTTPStatus
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence

from sglang.srt.beam_search.fork import free_member_rows
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req, RetractionAction
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.exit_ledger import record_exit
from sglang.srt.managers.utils import make_abort_req
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.common import (
    backup_kv_cache,
    discard_kv_cache_backup,
    evict_from_tree_cache,
    holds_kv_resources,
    release_kv_cache,
)
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.runtime_context import get_disagg

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.beam_search.coordinator import BeamCoordinator
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    from sglang.srt.managers.io_struct import AbortReq, FinishReasonDict
    from sglang.srt.mem_cache.allocator.prefill import NoKVPrefillCapacity
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime import (
        UocrSchedulerRuntime,
    )
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool


class RequestRetirer:
    """Ends requests and releases what they hold: `abort` for one no launched
    step reports (sends the abort output), `retire_unadmitted` for one rejected
    before it was queued (streams its output), `release` for one its caller
    ended and sends. Each takes the request out of the list it is still in: a
    request ended on its way between lists leaves for none."""

    def __init__(
        self,
        *,
        tree_cache: BasePrefixCache,
        beam_coordinator: BeamCoordinator,
        hisparse_coordinator: Optional[HiSparseCoordinator],
        uocr_runtime: Optional[UocrSchedulerRuntime],
        sampling_params_pool: SamplingParamsPool,
        send_abort_output: Callable[[AbortReq, Req], None],
        stream_output: Callable[..., None],
        prefill_capacity: Optional[NoKVPrefillCapacity] = None,
    ):
        self.tree_cache = tree_cache
        self.beam_coordinator = beam_coordinator
        self.hisparse_coordinator = hisparse_coordinator
        self.uocr_runtime = uocr_runtime
        self.sampling_params_pool = sampling_params_pool
        self.send_abort_output = send_abort_output
        self.stream_output = stream_output
        self.prefill_capacity = prefill_capacity
        # Called once per ended request; gamma-Ada records its latency.
        self.release_observer: Optional[Callable[[Req], None]] = None

    def abort(
        self,
        req: Req,
        *,
        reason: Optional[FINISH_ABORT] = None,
        finished_reason: Optional[FinishReasonDict] = None,
        checkpoint: bool = False,
    ) -> None:
        """Abort a request no launched step reports: one aborted in a queue or
        the chunked slot, or refused at the waiting-queue door. ``reason`` is the
        request's own finish reason and ``finished_reason`` what the tokenizer
        receives."""
        # Finished in place, so a later abort in the same intake skips it.
        if req.finished_reason is None:
            req.finish_outside_step(reason or FINISH_ABORT())
        self.send_abort_output(
            make_abort_req(req, finished_reason=finished_reason), req
        )
        self.release(req, checkpoint=checkpoint)

    def retire_unadmitted(self, req: Req) -> None:
        """Finish a request rejected before it was queued. It holds no device KV,
        but the release still frees its streaming session, its cache prefetch
        retry and a retracted request's host KV backup."""
        # An already set `finished_reason` is what the client receives.
        reason = req.finished_reason or req.to_finish
        req.time_stats.trace_ctx.abort(abort_info={"reason": reason.message})
        req.update_finish_state()
        self.release(req, checkpoint=False)
        if req.session is not None and req.session.streaming:
            req.session = None
        self.stream_output([req], req.return_logprob)

    def release(self, req: Req, *, checkpoint: bool) -> None:
        """Give back what an ended request holds; the caller finishes and streams it."""
        _leave_owner_list(req)
        record_exit(req, "release")
        if self.release_observer is not None:
            self.release_observer(req)
        self.sampling_params_pool.release(req)
        if isinstance(req.finished_reason, FINISH_ABORT):
            self._detach(req)
            if req.session is not None and req.session.streaming:
                # Returning a failed loan detaches its slot. A subsequent tree
                # insert would bypass the session's history sharing policy.
                checkpoint = False
            # A checkpoint hands the KV to the cache, whose store settles the attempt.
            if not checkpoint:
                self.tree_cache.finish(
                    req.cache_request_handle, CacheRequestOutcome.ABORT
                )
            # No-op once the group retired; member rows are not freed here.
            self.beam_coordinator.retire_group(req)
        discard_kv_cache_backup(req, self.tree_cache)
        # HiSparse clears its mapping of the row before the row is freed.
        if req.kv.holds_kv and self.hisparse_coordinator is not None:
            self.hisparse_coordinator.release_request(req)
        self._release_request_memory(req, checkpoint=checkpoint)

        # The terminal outcome belongs to the append even when it has no row.
        # Returning a row for a retry never passes this boundary.
        if req.session is not None and req.session.streaming:
            if isinstance(req.finished_reason, FINISH_ABORT):
                req.session.abort_req(req)
            elif req.finished_reason is not None:
                req.session.finish_req(req)

    def retract(self, req: Req, *, evict_for_req_count: int, offload_kv: bool) -> bool:
        """Release the row, make room for pending decode steps and report resumability."""
        self._prepare_retraction(req)
        action = self._prepare_resume(req=req, offload_kv=offload_kv)
        self._release_for_retraction(req, evict_for_req_count=evict_for_req_count)
        if action is RetractionAction.RESTART_GENERATION:
            req.discard_unsent_output()
        req.reset_for_retract()
        return action is not RetractionAction.ABORT

    def retract_to_abort(
        self, req: Req, *, reason: FINISH_ABORT, evict_for_req_count: int
    ) -> None:
        # The caller sends the abort after filtering the batch. No backup is needed.
        if not isinstance(req.to_finish, FINISH_ABORT):
            req.request_finish(reason)
        self._prepare_retraction(req)
        self._release_for_retraction(req, evict_for_req_count=evict_for_req_count)
        req.reset_for_retract()

    def _prepare_retraction(self, req: Req) -> None:
        if req.beam_group is not None:
            # Before the leader's release: the member rows are found through its
            # lockstep allocated length.
            free_member_rows(
                req.beam_group,
                kv_storage_of(
                    self.tree_cache.req_to_token_pool,
                    self.tree_cache.token_to_kv_pool_allocator,
                ),
            )
        if req.kv.holds_kv and self.hisparse_coordinator is not None:
            self.hisparse_coordinator.release_request(req)

        if req.eviction_request is not None and not isinstance(
            req.finished_reason, FINISH_ABORT
        ):
            # Attention-eviction sessions cannot replay evicted history after retract;
            # mark finished_reason as FINISH_ABORT without clearing a pending
            # req.to_finish abort reason set by retract_to_abort during OOM handling.
            abort_reason = (
                req.to_finish
                if isinstance(req.to_finish, FINISH_ABORT)
                else FINISH_ABORT(
                    "Attention-eviction sessions cannot replay shortened history after "
                    "retraction. Close this episode and reduce admitted concurrency.",
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
            )
            req.finish_outside_step(abort_reason)

    def _prepare_resume(self, *, req: Req, offload_kv: bool) -> RetractionAction:
        # A cancellation can arrive just before memory pressure forces a
        # retraction. It must not start another prefill or a host backup.
        if isinstance(req.to_finish, FINISH_ABORT):
            return RetractionAction.ABORT
        disagg = get_disagg()
        if disagg.disaggregation_mode != "decode":
            action = req.reprefill_action()
            if (
                action is RetractionAction.RESTART_GENERATION
                and not req.try_restore_grammar()
            ):
                return RetractionAction.ABORT
            return action

        # Both restore paths need the last output as the next decode input.
        if offload_kv:
            resumable = backup_kv_cache(
                req,
                self.tree_cache,
                self.tree_cache.req_to_token_pool,
                self.tree_cache.token_to_kv_pool_allocator,
                disagg.disaggregation_decode_retraction_backup,
            )
        else:
            resumable = req.resumable_by_rebootstrap
        return RetractionAction.KEEP_OUTPUT if resumable else RetractionAction.ABORT

    def _release_for_retraction(self, req: Req, *, evict_for_req_count: int) -> None:
        if req.eviction_request is not None and req.session is not None:
            req.session.abort_eviction(req)
        # TODO (csy): for preempted requests, we may want to insert into the tree
        self._release_request_memory(req, checkpoint=False)
        # NOTE(lsyin): we should use the newly evictable memory instantly.
        num_tokens = evict_for_req_count * envs.SGLANG_RETRACT_DECODE_STEPS.get()
        evict_from_tree_cache(self.tree_cache, num_tokens)

    def _release_request_memory(self, req: Req, *, checkpoint: bool) -> None:
        if self.prefill_capacity is not None:
            self._release_prefill_row(req)
        elif holds_kv_resources(req):
            release_kv_cache(req, self.tree_cache, checkpoint=checkpoint)

    def _release_prefill_row(self, req: Req) -> None:
        if self.prefill_capacity.release_request(req):
            self.tree_cache.unlock(req.lock)
            req.lock = None

    def release_completed_prefill_capacity(self, reqs: Sequence[Req]) -> None:
        # An abort can leave a launched request's row reserved until the result fence.
        for req in reqs:
            self._release_prefill_row(req)

    def rollback_prefill_capacity(self, reqs: Sequence[Req]) -> None:
        if self.prefill_capacity is not None:
            for req in reqs:
                self.sampling_params_pool.release(req)
                self.prefill_capacity.release_request(req)
                self.tree_cache.unlock(req.lock)
                req.lock = None

    def abort_retracted(self, req: Req, *, reason: FINISH_ABORT) -> None:
        """Send the abort without finishing a row that an in-flight step still holds."""
        _leave_owner_list(req)
        record_exit(req, "abort_retracted")
        # retract kept the penalty index for the re-admission.
        self.sampling_params_pool.release(req)
        self._detach(req)
        if req.session is not None and req.session.streaming:
            req.session.abort_req(req)
        # retract released the KV without a checkpoint.
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        self.beam_coordinator.retire_group(req)
        self.send_abort_output(
            make_abort_req(req, finished_reason=reason.to_json()), req
        )

    def abandon(self, req: Req, error: Exception) -> None:
        """Take out a request whose release raised `error`, freeing nothing.
        A failed release is a bug: CI raises it."""
        if envs.SGLANG_IS_IN_CI.get():
            raise error
        logger.error(
            f"Release of request {req.rid} (bootstrap room {req.bootstrap_room}) "
            "failed; abandoning what it holds",
            exc_info=error,
        )
        if req.owner_list is None:
            return
        _leave_owner_list(req)
        record_exit(req, "abandon")

    def settle_output(self, req: Req) -> None:
        """Take a released request out of the list holding its final output;
        its release already recorded the exit."""
        _leave_owner_list(req)

    def _detach(self, req: Req) -> None:
        """Drop an aborted request from the components tracking it and free its
        media, but no KV or rows. `release` runs it before the KV goes: uOCR's
        drop tells unadmitted prefix slots from row-owned ones by `holds_kv`."""
        # Counted before the media goes: the output sent after still reports it.
        req.get_mm_token_counts()
        req.release_mm_inputs_on_abort()
        if req.session is not None:
            if req.session.streaming:
                if req.eviction_request is not None:
                    req.session.abort_eviction(req)
            elif req.dllm_config is not None and req.session.turns.get(req.rid) is req:
                req.session.turns.pop(req.rid, None)
        if self.uocr_runtime is not None:
            self.uocr_runtime.on_req_dropped(req)


def stream_then_release(
    stream: Callable[[], None],
    reqs: Sequence[Req],
    release_ops: List[Callable[[], None]],
) -> None:
    """Send reqs, then run release_ops with each req's pre-send finished_len."""
    lens_before = [req.finished_len for req in reqs]
    stream()
    lens_sent = [req.finished_len for req in reqs]
    for req, finished_len in zip(reqs, lens_before):
        req.finished_len = finished_len
    run_release_ops(release_ops)
    for req, finished_len in zip(reqs, lens_sent):
        req.finished_len = finished_len


def run_release_ops(release_ops: List[Callable[[], None]]) -> None:
    for op in release_ops:
        op()
    release_ops.clear()


def _leave_owner_list(req: Req) -> None:
    if req.owner_list is not None:
        req.owner_list._leave([req])
