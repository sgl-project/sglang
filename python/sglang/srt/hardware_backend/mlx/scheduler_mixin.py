"""MLX overlap scheduling mixin for the SGLang scheduler.

Provides ``event_loop_overlap_mlx``, which pipelines MLX forward
passes by keeping two in-flight lazy graphs queued on the GPU while
the scheduler runs its CPU-side bookkeeping on the tokens of the
older one.  The lazy-graph primitives live in
``hardware_backend/mlx/tp_worker.py`` and ``model_runner.py``.

Each request's attention KV lives in per-request, per-layer
``ContiguousAttentionKVCache`` objects that ``MLXAttentionWrapper`` mutates
in place during the forward pass. Chained decodes reuse the same cache objects:
step N+1's graph reads step N's lazy writes via MLX's dependency tracking, so
the GPU runs both steps back-to-back with no idle gap.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, List, Optional

import mlx.core as mx

from sglang.srt.managers.overlap_utils import resolve_forward_inputs
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.runtime_context import get_device
from sglang.srt.utils import DynamicGradMode

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.mlx.tp_worker import MlxLaunch
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler


@dataclass
class MlxPendingJob:
    """Unfinished MLX work and graphs queued on the GPU.

    Attributes:
        launch: The :class:`MlxLaunch` this job is waiting on — the lazy
            token handle plus the prefill / extend / decode pendings the
            forward produced, and the mode that drives finalise dispatch
            and whether chaining is safe.
        batch_copy: Snapshot of the :class:`ScheduleBatch` at launch
            time.  Decoupled from the live batch so
            ``process_batch_result`` can update request state without
            racing against the next scheduling decision.
        schedule_batch: The full scheduler batch.  Unlike ``batch_copy``,
            this keeps allocator/cache fields needed when a prefill batch
            becomes the next running decode batch.
        reqs: Snapshot of ``batch.reqs`` at launch time.  The overlap
            loop uses this to check ``req.finished()`` on the previous
            step's request list without holding a reference to the
            mutable batch object.
    """

    launch: MlxLaunch
    batch_copy: ScheduleBatch
    schedule_batch: ScheduleBatch
    reqs: List[Req]
    # See SchedulerMlxOverlapMixin._mlx_batch_chain_safe.
    chain_safe: bool = True
    # Captured at launch when batch.return_logprob, exactly like
    # Scheduler.run_batch does for the CUDA paths (the live values mutate
    # before output processing).
    extend_input_len_per_req: Optional[List[int]] = None
    extend_logprob_start_len_per_req: Optional[List[int]] = None


class SchedulerMlxOverlapMixin:
    """Mixin that adds MLX overlap scheduling to :class:`Scheduler`."""

    def _mlx_batch_chain_safe(self: Scheduler, batch: ScheduleBatch) -> bool:
        """False when per-step CPU logit state forbids chained decode.

        Grammar vocab masks and custom logit processors depend on the
        previous token being materialized; a chained step is built before
        that, so those batches launch fresh every step.
        """
        if not get_device().mlx_enable_sampling:
            return True
        sampling_info = batch.sampling_info
        if sampling_info is None:
            return True
        return not (batch.has_grammar or sampling_info.facts.custom_logit_processor)

    def _prepare_mlx_launch(self: Scheduler, batch: ScheduleBatch):
        """Stamp scheduler bookkeeping before an MLX forward is launched."""
        # Before graph construction / mx.async_eval: the profiler predicate run
        # while finalizing the previous step would profile at least one queued
        # decode beyond the requested step count.
        self._on_step_launch(batch)

    def _finalize_mlx_pending_job(self: Scheduler, pending: MlxPendingJob):
        result = self.tp_worker.finalize_mlx_result(pending.launch, pending.reqs)
        result.extend_input_len_per_req = pending.extend_input_len_per_req
        result.extend_logprob_start_len_per_req = (
            pending.extend_logprob_start_len_per_req
        )
        if result.next_token_ids is not None:
            pending.batch_copy.input_ids = result.next_token_ids
            pending.schedule_batch.input_ids = result.next_token_ids
        self.last_batch = pending.schedule_batch
        self.process_batch_result(pending.batch_copy, result)

        # Prefill can finish a request without reaching a decode batch. Release
        # its private MLX state after result processing has preserved any radix
        # cache entries. A chained decode may still need the state to finalize.
        finished_rids = {req.rid for req in pending.reqs if req.finished()}
        if finished_rids:
            for job in self.result_queue:
                if job is not pending:
                    finished_rids.difference_update(req.rid for req in job.reqs)
            for rid in finished_rids:
                self.tp_worker.remove_request_state(rid)

    def _drain_mlx_pending_jobs(self: Scheduler):
        """Finalize and process every launched job, oldest first."""
        while self.mlx_pending_jobs:
            self._finalize_mlx_pending_job(self.mlx_pending_jobs.popleft())

    @DynamicGradMode()
    def event_loop_overlap_mlx(self: Scheduler):
        """MLX-specific overlap loop modelled on ``mlx_lm.generate.generate_step``.

        At steady state we keep TWO in-flight MLX graphs queued on the
        GPU:

        * ``pending_curr`` — the step whose tokens we are about to block
          on and feed into the scheduler's bookkeeping.
        * ``pending_next`` — the step that was built on top of
          ``pending_curr``'s still-lazy output tokens via
          ``async_chained_decode_mlx`` and has already been handed to
          ``mx.async_eval``.  Because MLX tracks the full dependency
          graph, the GPU will execute ``pending_next`` back-to-back
          with ``pending_curr`` — there is no scheduling gap on the
          device.

        Bookkeeping timeline for a steady-state decode loop:

            iter k:
              build pending_next  (CPU graph build + mx.async_eval; cheap)
              block on pending_curr via .tolist() (wait only on curr's tokens)
              process_batch_result(pending_curr)   <-- GPU is running pending_next
              pending_curr = pending_next

        The chain is broken (we fall back to a "schedule + launch" step)
        whenever any of the following holds:

        * ``pending_curr`` is not a pure decode (e.g. prefill/extend).
        * The waiting queue has new requests that need prefill.
        * Any req in ``pending_curr`` just finished this iteration, so
          the composition for ``pending_next`` would need to shrink.

        When the chain breaks mid-flight we still finalise the
        already-launched ``pending_next`` normally (its tokens are
        valid for all surviving reqs).  With RadixCache-backed caches
        (#21509) there is no ``extract_cache`` step: per-request caches
        are the source of truth and are never merged into a shared
        batched buffer.
        """

        def _launch_fresh(batch: ScheduleBatch) -> MlxPendingJob:
            self._prepare_mlx_launch(batch)
            # As Scheduler.run_batch does before each launch.
            if self.is_generation:
                self._set_sampling_launch_state(batch)
            # Materialize batch.input_ids from CPU staging (prefill) or the
            # FutureMap relay (decode) before the forward. With deferred input
            # materialization, get_next_batch_to_run leaves input_ids unset; the
            # CUDA paths call resolve_forward_inputs for this, but the MLX overlap
            # loop must do it too, otherwise async_forward_batch_generation_mlx
            # dereferences a None input_ids.
            resolve_forward_inputs(batch, self.future_map)
            launch = self.tp_worker.async_forward_batch_generation_mlx(batch)
            extend_input_len_per_req = None
            extend_logprob_start_len_per_req = None
            if batch.return_logprob:
                # Mirror Scheduler.run_batch's launch-time copy.
                extend_input_len_per_req = (
                    list(batch.extend_lens) if batch.forward_mode.is_extend() else None
                )
                extend_logprob_start_len_per_req = batch.extend_logprob_start_lens
            return MlxPendingJob(
                launch=launch,
                batch_copy=batch.copy(),
                schedule_batch=batch,
                reqs=list(batch.reqs),
                chain_safe=self._mlx_batch_chain_safe(batch),
                extend_input_len_per_req=extend_input_len_per_req,
                extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
            )

        def _launch_chained(prev: MlxPendingJob) -> MlxPendingJob:
            assert prev.launch.decode is not None
            # Composition is identical to prev: every scheduler-side field
            # carries over, and only a fresh batch copy of the same
            # underlying ScheduleBatch is needed so process_batch_result
            # updates the same req objects with the new token.
            batch_copy = prev.batch_copy.copy()
            self._prepare_mlx_launch(batch_copy)
            # Keep the live scheduler batch's iteration aligned: when the
            # chain breaks, prepare_for_decode() may run SWA maintenance
            # before the next fresh launch gets a chance to re-stamp it.
            prev.schedule_batch.forward_iter = batch_copy.forward_iter
            return replace(
                prev,
                launch=self.tp_worker.async_chained_decode_mlx(prev.launch.decode),
                batch_copy=batch_copy,
            )

        while True:
            if self.gracefully_exit:
                # A lookahead job may already be queued by mx.async_eval but
                # not finalized. Drain Metal work before the scheduler starts
                # releasing host resources during graceful teardown.
                mx.synchronize()
                break

            self.increment_scheduler_iterations()

            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            # In-flight jobs live in self.mlx_pending_jobs across iterations, so
            # a retract-mode pause_generation can drain them.  At most one is
            # left here.
            pending_curr = self.mlx_pending_jobs[0] if self.mlx_pending_jobs else None
            pending_next = None

            # 1. If pending_curr is a pure decode AND no new prefill is waiting,
            #    build pending_next on top of it NOW — before we block on curr.
            can_chain = (
                pending_curr is not None
                and pending_curr.launch.mode == "decode"
                and pending_curr.launch.decode is not None
                and pending_curr.chain_safe
                and not self.waiting_queue
                # A request taken out since the launch must not run on its
                # released row.
                and all(req in self.running_reqs for req in pending_curr.reqs)
            )
            if can_chain:
                # Build + launch the chained step BEFORE we block on
                # pending_curr — this is the "no idle gap" trick.
                # GPU now has 2 steps queued.
                pending_next = _launch_chained(pending_curr)
                self.mlx_pending_jobs.append(pending_next)

            # 2. Finalize/process on pending_curr's tokens.  (GPU is already
            #    executing pending_next at this point.)
            if pending_curr is not None:
                self._finalize_mlx_pending_job(pending_curr)
                self.mlx_pending_jobs.popleft()

            # 3. Decide whether pending_next is still valid (if no reqs finished)
            #    and promote it: it stays queued as the next pending_curr.
            finished_any = any(
                req.finished() for req in (pending_next.reqs if pending_next else [])
            )
            new_prefill_waiting = bool(self.waiting_queue)
            if (
                pending_next is not None
                and not finished_any
                and not new_prefill_waiting
            ):
                self.cur_batch_for_debug = pending_next.schedule_batch
                self.last_batch = pending_next.schedule_batch
                self.invariant_checker.run(CheckPhase.BUSY, pending_next.schedule_batch)
                continue

            # 4. Chain is broken. Finalise pending_next (if any), then
            #    schedule fresh.
            if pending_next is not None:
                self._finalize_mlx_pending_job(pending_next)
                self.mlx_pending_jobs.popleft()
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            next_batch = plan.batch_to_run
            self.cur_batch_for_debug = next_batch
            if next_batch:
                self.mlx_pending_jobs.append(_launch_fresh(next_batch))
            else:
                self._sched_idled = True
                self.on_idle()

            self.last_batch = next_batch
            self.invariant_checker.run(CheckPhase.BUSY, next_batch)
