from __future__ import annotations

import logging
import os
import re
import time
from array import array
from functools import partial
from typing import TYPE_CHECKING, Callable, List, Optional, Set

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.req import DllmReqPhase
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import (
    stream_then_release,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.runtime_context import get_exec, get_schedule

logger = logging.getLogger(__name__)
_DLLM_TRACE_REQUEST_PREFIX = os.environ.get("SGLANG_DLLM_TRACE_REQUEST_PREFIX")
if _DLLM_TRACE_REQUEST_PREFIX == "":
    _DLLM_TRACE_REQUEST_PREFIX = None
if _DLLM_TRACE_REQUEST_PREFIX is None and os.environ.get("SIGMA_DEMO_TRACE") == "1":
    _DLLM_TRACE_REQUEST_PREFIX = "demo-trace-"


if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult


class SchedulerDllmMixin:
    def init_diffusion_llm(self: Scheduler):
        self.dllm_config = (
            DllmConfig.from_server_args(self.server_args)
            if get_exec().dllm.dllm_algorithm is not None
            else None
        )
        if (
            self.dllm_config is not None
            and self.dllm_config.algorithm == "NemotronFastDiffuser"
            and self.max_req_input_len < 2
        ):
            raise ValueError(
                f"NemotronFastDiffuser block_size ({self.dllm_config.block_size}) "
                f"leaves no prompt headroom "
                f"(max_req_len={self.max_req_len}, "
                f"max_req_input_len={self.max_req_input_len})"
            )
        sigma = (
            self.dllm_config is not None
            and self.dllm_config.algorithm == "SigmaDiffusion"
        )
        self._sigma_options = self.dllm_config.algorithm_config if sigma else {}
        self._sigma_static_batching = sigma and (
            self._sigma_options.get("static_batching", False)
            or os.environ.get("SIGMA_STATIC_BENCHMARK") == "1"
        )
        if (
            self._sigma_static_batching
            and self.enable_priority_scheduling
            and not get_schedule().disable_priority_preemption
        ):
            raise ValueError(
                "Sigma static cohorts require priority preemption to be disabled"
            )
        self._sigma_idle_started_at = None
        self._sigma_pending_cohort = None
        self._last_dllm_bonus_pending = True
        self.dllm_manager = DllmManager(
            dllm_config=self.dllm_config,
            abort=self._abort_dllm_req,
        )

    def _abort_dllm_req(self: Scheduler, req: Req) -> None:
        self.request_retirer.abort(req)
        logger.debug(f"Abort dLLM queued request. {req.rid=}")

    def validate_dllm_request(self: Scheduler, req: Req) -> Optional[str]:
        if self.dllm_config is None:
            return None
        return self.dllm_config.validate_request(req)

    def get_new_batch_dllm(
        self: Scheduler, running_batch: ScheduleBatch, staged: List[Req]
    ) -> Optional[ScheduleBatch]:
        """Generate a new batch for DLLM (Diffusion LLM) scheduling."""
        if self.enable_priority_preemption:
            running_batch.batch_is_full = False

        # Early exit if batch is full or no requests available
        # An idle static cohort must still reach its deadline when the live
        # request limit or available rows are exhausted.
        static_waiting = (
            self._sigma_static_batching
            and self.waiting_queue
            and not running_batch.reqs
            and not staged
            and self.dllm_manager.is_empty()
        )
        if not static_waiting and self._should_skip_prefill(
            running_batch=running_batch
        ):
            if not self.waiting_queue:
                self._sigma_idle_started_at = None
                self._sigma_pending_cohort = None
            return None

        running_bs = len(running_batch.reqs)
        self._ack_waiting_health_checks()
        if not self._sigma_static_batching:
            if self._should_coalesce_idle_dllm_batch(running_batch, staged):
                return None
            self.waiting_queue.reorder(
                self.schedule_planner.calc_priority(self.waiting_queue)
            )

        # Create prefill adder with resource constraints
        adder = self._create_dllm_prefill_adder(running_bs, running_batch=running_batch)

        # The last round's requests start their next block.
        for req in staged:
            req.init_next_round_input()
        cohort = self._fetch_waiting_reqs(running_batch, staged)
        if cohort:
            if not self._admit_initial_static_cohort(adder, cohort, running_batch):
                return None
            forward_mode = ForwardMode.EXTEND
        else:
            forward_mode = self._process_dllm_batches(
                adder, running_batch=running_batch
            )

        can_run_list = adder.can_run_list
        if not can_run_list:
            return None

        if self.dllm_config.algorithm == "SigmaDiffusion" and all(
            req.sampling_params.sampling_seed is not None for req in can_run_list
        ):
            can_run_list.sort(
                key=lambda req: (
                    req.sampling_params.sampling_seed,
                    tuple(req.origin_input_ids),
                    req.dllm_block_offset,
                )
            )

        # Record metrics and update state
        set_time_batch(can_run_list, "set_forward_entry_time")
        self._update_state_for_batch(adder)

        # Create and prepare batch
        new_batch = self._create_dllm_batch(
            can_run_list, forward_mode, adder=adder, running_batch=running_batch
        )
        return new_batch

    def process_batch_result_dllm(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ):
        # Commits every row without a membership check, so no step may be in
        # flight when a request leaves; server args turn overlap off for dLLM.
        assert not get_schedule().launches_before_result, (
            "dLLM requires overlap scheduling off"
        )
        if result.copy_done is not None:
            result.copy_done.synchronize()

        if (
            self.dllm_config.requires_separate_context_encoding
            and not batch.forward_mode.is_dllm_extend()
        ):
            # A causal context pass can seed the following denoising block.
            if result.dllm_algo_state is not None:
                for req, state in zip(batch.reqs, result.dllm_algo_state):
                    req.dllm_algo_state = state
                    req.dllm_bonus_pending = False
            if getattr(self.dllm_config, "algorithm", None) in (
                "SigmaDiffusion",
                "SigmaSelfSpec",
            ):
                prefill_only = [
                    req
                    for req in batch.reqs
                    if req.is_prefill_only and req.extend_end == req.dllm_block_offset
                ]
                release_ops = []
                for req in prefill_only:
                    req.finish_outside_step(FINISH_LENGTH(length=0))
                    req.time_stats.set_completion_time()
                    release_ops.append(
                        partial(
                            self.request_retirer.release,
                            req,
                            checkpoint=self._sigma_options.get(
                                "radix_prefix_reuse", False
                            ),
                        )
                    )
                if prefill_only:
                    stream_then_release(
                        stream=lambda: self.output_streamer.stream_output(
                            prefill_only, batch.return_logprob
                        ),
                        reqs=prefill_only,
                        release_ops=release_ops,
                    )
            self.metrics_reporter.report_prefill_stats(
                batch=batch,
                prefill_stats=batch.prefill_stats,
                can_run_cuda_graph=result.can_run_cuda_graph,
                dp_cooperation_info=batch.dp_cooperation_info,
            )
            return

        fdfo_mode = self.dllm_config.first_done_first_out_mode
        assert not fdfo_mode or result.accept_length_per_req_cpu is not None, (
            "FDFO dLLM result is missing accept lengths."
        )

        # FDFO also commits unresolved blocks so their KV can be reused.
        if fdfo_mode or result.next_token_ids:
            block_size = self.dllm_config.block_size
            algo_states = result.dllm_algo_state

            self.token_to_kv_pool_allocator.free_group_begin()
            release_ops: List[Callable[[], None]] = []
            for idx in range(batch.batch_size()):
                req = batch.reqs[idx]

                if not fdfo_mode:
                    next_token_ids = result.next_token_ids[idx].tolist()
                    if self.dllm_config.commits_verified_prefix:
                        self._commit_verified_dllm_tokens(
                            req,
                            next_token_ids,
                            result.accept_length_per_req_cpu[idx],
                            release_ops,
                        )
                        continue
                    new_tokens = len(next_token_ids)
                    if new_tokens == 0:
                        continue

                    req.full_untruncated_fill_ids[
                        req.extend_end - new_tokens : req.extend_end
                    ] = array("q", next_token_ids)
                    self.metrics_reporter.num_generated_tokens += new_tokens

                    req.output_ids.extend(next_token_ids)
                    req.update_finish_state(new_accepted_len=new_tokens)
                    if _DLLM_TRACE_REQUEST_PREFIX is not None and req.rid.startswith(
                        _DLLM_TRACE_REQUEST_PREFIX
                    ):
                        logger.info(
                            "dllm_block_commit %s %d %d",
                            req.rid,
                            time.perf_counter_ns(),
                            len(req.output_ids),
                        )
                    self._finish_dllm_request_if_needed(req, release_ops)
                    continue

                next_token_ids = result.next_token_ids[idx]
                assert len(next_token_ids) == block_size

                if result.accept_length_per_req_cpu[idx] == 0:
                    # Unresolved: keep partial state and KV for the next FDFO round.
                    req.dllm_incomplete_ids = array("q", next_token_ids)
                    req.dllm_algo_state = (
                        algo_states[idx] if algo_states is not None else None
                    )
                    continue

                req.dllm_incomplete_ids = array("q")
                req.dllm_algo_state = None

                # Mirror the resolved block into the committed fill ids so the
                # prefix cache keys on the real tokens, not the mask block, next
                # round. Index relative to extend_end (the truncated/
                # committed length), which can be shorter than
                # full_untruncated_fill_ids when the staging adder truncates the
                # block to the KV budget.
                req.full_untruncated_fill_ids[
                    req.extend_end - block_size : req.extend_end
                ] = array("q", next_token_ids)

                len_input = len(req.origin_input_ids)
                len_fill = req.extend_end
                if len_fill <= len_input:
                    continue

                if len_fill - len(next_token_ids) < len_input:
                    next_token_ids = next_token_ids[len_input - len_fill :]

                self.metrics_reporter.num_generated_tokens += len(next_token_ids)
                req.output_ids.extend(next_token_ids)
                req.update_finish_state(new_accepted_len=len(next_token_ids))
                if _DLLM_TRACE_REQUEST_PREFIX is not None and req.rid.startswith(
                    _DLLM_TRACE_REQUEST_PREFIX
                ):
                    logger.info(
                        "dllm_block_commit %s %d %d",
                        req.rid,
                        time.perf_counter_ns(),
                        len(req.output_ids),
                    )
                self._finish_dllm_request_if_needed(req, release_ops)

            stream_then_release(
                stream=lambda: self.output_streamer.stream_output(
                    batch.reqs, batch.return_logprob
                ),
                reqs=batch.reqs,
                release_ops=release_ops,
            )
            self.token_to_kv_pool_allocator.free_group_end()

        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=result.can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )

    def _finish_dllm_request_if_needed(
        self: Scheduler, req: Req, release_ops: List[Callable[[], None]]
    ) -> None:
        if (
            not req.finished()
            and req.seqlen + self.dllm_config.block_size > self.model_config.context_len
        ):
            req.finish_outside_step(
                FINISH_LENGTH(
                    length=len(req.output_ids),
                    ignored_stop_position=req.ignored_stop_token_len,
                )
            )

        if req.finished():
            publish_clean_prefix = (
                self.dllm_config.requires_separate_context_encoding
                and self._sigma_options.get("radix_prefix_reuse", False)
            )
            if publish_clean_prefix:
                self._trim_dllm_volatile_kv(req)
            release_ops.append(
                partial(
                    self.request_retirer.release,
                    req,
                    checkpoint=(
                        not self.dllm_config.requires_separate_context_encoding
                        or publish_clean_prefix
                    ),
                )
            )
            req.time_stats.set_completion_time()

    def _commit_verified_dllm_tokens(
        self: Scheduler,
        req: Req,
        tokens: list[int],
        accepted: int,
        release_ops: List[Callable[[], None]],
    ) -> None:
        prefix_len = req.dllm_block_offset
        output_start = len(req.output_ids)
        remaining = min(
            req.sampling_params.max_new_tokens - output_start,
            self.model_config.context_len - prefix_len,
        )
        assert len(tokens) == accepted + 1 and remaining > 0
        tokens = tokens[:remaining]
        req.output_ids.extend(tokens)
        req.update_finish_state(new_accepted_len=len(tokens))
        output_end = len(req.output_ids_through_stop)
        del req.output_ids[output_end:]
        req.full_untruncated_fill_ids[prefix_len:] = req.output_ids[output_start:]
        req.dllm_algo_state = None

        # The bonus already belongs to the output. Its clean KV is written by
        # the next context pass, so only retained draft positions are reusable.
        retained = output_end - output_start
        self._trim_dllm_kv(req, prefix_len + min(accepted, retained))
        self.metrics_reporter.num_generated_tokens += retained
        self._finish_dllm_request_if_needed(req, release_ops)
        req.dllm_bonus_pending = (
            self.dllm_config.fuse_bonus_draft
            and not req.finished()
            and retained == accepted + 1
        )

    def _trim_dllm_volatile_kv(self: Scheduler, req: Req) -> None:
        context_len = req.dllm_block_offset
        assert req.extend_end == context_len + self.dllm_config.block_size
        self._trim_dllm_kv(req, context_len)

    def _trim_dllm_kv(self: Scheduler, req: Req, context_len: int) -> None:
        assert req.kv is not None and req.kv.req_pool_idx is not None

        allocated_len = req.kv.kv_allocated_len
        page_size = self.token_to_kv_pool_allocator.page_size
        free_start = -(-context_len // page_size) * page_size
        if free_start < allocated_len:
            slots = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, free_start:allocated_len
            ]
            self.token_to_kv_pool_allocator.free_segment(slots, start_pos=free_start)

        req.kv.set_row_len(context_len)
        assert req.kv.max_evicted_seqlen <= context_len
        req.extend_end = context_len

    def _stash_dllm_context(self: Scheduler, req: Req) -> None:
        self._trim_dllm_volatile_kv(req)
        self.stash_chunked_request(req)

    def finish_dllm_forward(self: Scheduler, req: Req) -> None:
        """Commit or discard KV after one scheduler-visible dLLM forward."""
        fdfo_mode = self.dllm_config.first_done_first_out_mode
        if fdfo_mode and req.dllm_incomplete_ids:
            return

        if req.is_dllm_prefill():
            self.stash_chunked_request(req)
        elif (
            self.dllm_config.requires_separate_context_encoding
            and not self.dllm_config.commits_verified_prefix
        ):
            self._stash_dllm_context(req)
        else:
            # The row stays with the request between blocks: a later abort
            # releases its KV and tree lock through it.
            self.stash_chunked_request(req)

    def _should_coalesce_idle_dllm_batch(self: Scheduler, running_batch, staged):
        delay = self._sigma_options.get("idle_batch_coalesce_ms", 0)
        if (
            not delay
            or running_batch.reqs
            or staged
            or not self.dllm_manager.is_empty()
            or len(self.waiting_queue)
            >= min(
                self.dllm_config.max_running_requests, self.get_num_allocatable_reqs(0)
            )
        ):
            self._sigma_idle_started_at = None
            return False

        now = time.monotonic()
        if self._sigma_idle_started_at is None:
            self._sigma_idle_started_at = now
        if (now - self._sigma_idle_started_at) * 1000 < delay:
            return True
        self._sigma_idle_started_at = None
        return False

    def _fetch_static_dllm_cohort(
        self: Scheduler, running_batch, staged
    ) -> Optional[List[Req]]:
        if running_batch.reqs or staged or not self.dllm_manager.is_empty():
            return None
        if not self.waiting_queue:
            self._sigma_pending_cohort = None
            return None
        first = self.waiting_queue[0]
        tagged = re.fullmatch(r"(static-[a-f0-9]+)-([1-8])-([0-7])", first.rid)
        if not tagged:
            self._sigma_pending_cohort = None
            if first.rid.startswith("static-"):
                self.request_retirer.abort(
                    first, reason=FINISH_ABORT("Invalid static cohort request ID")
                )
            elif self.get_num_allocatable_reqs(0) > 0:
                # Built-in startup warmup and ordinary singleton requests.
                running_batch.batch_is_full = False
                self.dllm_manager.add_waiting_reqs([first])
            return None

        name, size = tagged.group(1), int(tagged.group(2))
        ids = [f"{name}-{size}-{index}" for index in range(size)]
        members = {req.rid: req for req in self.waiting_queue if req.rid in ids}
        # Incomplete and resource-deferred cohorts share a bounded wait.
        now = time.monotonic()
        key = (name, size)
        if self._sigma_pending_cohort is None or self._sigma_pending_cohort[0] != key:
            self._sigma_pending_cohort = (key, now)
        if (
            int(tagged.group(3)) >= size
            or size > self.dllm_config.max_running_requests
            or now - self._sigma_pending_cohort[1] >= 5
        ):
            self._sigma_pending_cohort = None
            reason = FINISH_ABORT("Static cohort admission timed out or is invalid")
            for req in [first, *(req for req in members.values() if req is not first)]:
                self.request_retirer.abort(
                    req, reason=reason, finished_reason=reason.to_json()
                )
            return None
        if len(members) == size and size <= self.get_num_allocatable_reqs(0):
            return [members[rid] for rid in ids]
        return None

    def _admit_initial_static_cohort(
        self: Scheduler,
        adder: PrefillAdder,
        cohort: List[Req],
        running_batch: ScheduleBatch,
    ) -> bool:
        # Normal admission owns budgeting and prefix locks. There is no
        # allocation/forward until _create_dllm_batch. Host transfers, unlike
        # these prefix pins, cannot be unwound by discarding the adder.
        running_batch.batch_is_full = False
        self.process_dllm_incoming_reqs(
            adder, cohort, running_batch, initial_static_cohort=True
        )
        self._sigma_pending_cohort = None
        if len(adder.can_run_list) == len(cohort) and all(
            req.extend_end == req.dllm_block_offset for req in cohort
        ):
            self.dllm_manager.add_waiting_reqs(cohort)
            return True
        for req in adder.can_run_list:
            if not req.kv.holds_kv and not req.kv.holds_mamba:
                # RequestRetirer releases row-owned pins only.
                self.tree_cache.unlock(req.lock)
                req.lock = None
        reason = FINISH_ABORT("Insufficient resources for full static cohort")
        for req in cohort:
            self.request_retirer.abort(
                req, reason=reason, finished_reason=reason.to_json()
            )
        return False

    def _fetch_waiting_reqs(self: Scheduler, running_batch, staged):
        if self._sigma_static_batching:
            return self._fetch_static_dllm_cohort(running_batch, staged)
        # Calculate how many requests can be added to DLLM manager
        max_dllm_capacity = self.dllm_config.max_running_requests - len(
            self.dllm_manager.waiting_queue
        )
        num_requests_to_add = min(max_dllm_capacity, len(self.waiting_queue))

        if num_requests_to_add > 0:
            self.dllm_manager.add_waiting_reqs(self.waiting_queue[:num_requests_to_add])

    def _should_skip_prefill(self: Scheduler, running_batch: ScheduleBatch) -> bool:
        """Check if DLLM prefill should be skipped."""
        if (
            running_batch.batch_is_full or not self.waiting_queue
        ) and self.dllm_manager.is_empty():
            return True

        running_bs = len(running_batch.reqs)
        if (
            self.get_num_allocatable_reqs(running_bs) <= 0
            and self.dllm_manager.is_empty()
            and not self.enable_priority_preemption
        ):
            running_batch.batch_is_full = True
            return True

        return False

    def _create_dllm_prefill_adder(
        self: Scheduler, running_bs: int, running_batch: ScheduleBatch
    ) -> PrefillAdder:
        """Create a prefill adder configured for DLLM scheduling."""
        return PrefillAdder(
            self.page_size,
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            running_batch,
            self.new_token_ratio_tracker.current,
            self.max_prefill_tokens,
            self.chunked_prefill_size,
            running_bs if self.is_mixed_chunk else 0,
            self.priority_scheduling_preemption_threshold,
            prefill_max_requests=get_schedule().prefill_max_requests,
            dllm_config=self.dllm_config,
        )

    def _process_dllm_batches(
        self: Scheduler, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> ForwardMode:
        """Process prefill or decode batches for DLLM."""
        # Try prefill batch first
        prefill_reqs = self.dllm_manager.get_prefill_requests()
        if prefill_reqs:
            self._process_batch_by_phase(
                adder,
                prefill_reqs,
                DllmReqPhase.STAGING_PREFILL,
                DllmReqPhase.INCOMING_PREFILL,
                running_batch=running_batch,
            )
            if adder.can_run_list or not self.dllm_config.commits_verified_prefix:
                return (
                    ForwardMode.EXTEND
                    if self.dllm_config.requires_separate_context_encoding
                    else ForwardMode.DLLM_EXTEND
                )

        decode_reqs = self.dllm_manager.get_decode_requests()
        if self.dllm_config.fuse_bonus_draft:
            # Alternate widths and try the other one if the first group cannot fit.
            last = self._last_dllm_bonus_pending
            groups = [
                [req for req in decode_reqs if req.dllm_bonus_pending == pending]
                for pending in (not last, last)
            ]
        else:
            groups = [decode_reqs]
        for group in groups:
            self._process_batch_by_phase(
                adder,
                group,
                DllmReqPhase.STAGING_DECODE,
                DllmReqPhase.INCOMING_DECODE,
                running_batch=running_batch,
            )
            if adder.can_run_list:
                if self.dllm_config.fuse_bonus_draft:
                    self._last_dllm_bonus_pending = adder.can_run_list[
                        0
                    ].dllm_bonus_pending
                break
        return ForwardMode.DLLM_EXTEND

    def _process_batch_by_phase(
        self,
        adder: PrefillAdder,
        batch: List[Req],
        staging_phase: DllmReqPhase,
        incoming_phase: DllmReqPhase,
        running_batch: ScheduleBatch,
    ) -> None:
        """Process a batch, separating staging and incoming requests."""
        staging_reqs = [req for req in batch if req.dllm_phase == staging_phase]
        if staging_reqs:
            staging_result = self.process_dllm_staging_reqs(adder, staging_reqs)
            if staging_result != AddReqResult.CONTINUE:
                return

        incoming_reqs = [req for req in batch if req.dllm_phase == incoming_phase]
        if incoming_reqs:
            self.process_dllm_incoming_reqs(
                adder, incoming_reqs, running_batch=running_batch
            )

    def _update_state_for_batch(self: Scheduler, adder: PrefillAdder) -> None:
        """Update state for the batch."""

        if adder.preempt_list:
            for req in adder.preempt_list:
                self._add_request_to_queue(req)

    def _create_dllm_batch(
        self: Scheduler,
        can_run_list: List[Req],
        forward_mode: ForwardMode,
        adder: PrefillAdder,
        running_batch: ScheduleBatch,
    ) -> ScheduleBatch:
        """Create and prepare a new DLLM batch."""
        new_batch = ScheduleBatch.init_new(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.spec_algorithm,
            dllm_config=self.dllm_config,
        )
        new_batch.prepare_for_extend()
        self.sampling_params_pool.write(new_batch.reqs)
        new_batch.forward_mode = forward_mode
        new_batch.decoding_reqs = None

        # Record prefill stats for logging after forward
        from sglang.srt.managers.scheduler_components.metrics_reporter import (
            PrefillStats,
        )

        new_batch.prefill_stats = PrefillStats.from_adder(
            adder, running_batch.reqs, self.enable_priority_scheduling
        )

        return new_batch

    def process_dllm_incoming_reqs(
        self: Scheduler,
        adder: PrefillAdder,
        reqs: List[Req],
        running_batch: ScheduleBatch,
        *,
        initial_static_cohort: bool = False,
    ) -> AddReqResult:
        """Process incoming DLLM requests with resource allocation and preemption."""
        res = AddReqResult.CONTINUE
        for req in reqs:
            # Check if batch is full
            running_bs = len(running_batch.reqs)
            num_held_rows = sum(r.kv.holds_kv for r in adder.can_run_list)
            if len(adder.can_run_list) >= self.get_num_allocatable_reqs(
                running_bs, num_held_rows=num_held_rows
            ):
                running_batch.batch_is_full = True

            # Try preemption if batch is full
            if running_batch.batch_is_full:
                if not self.enable_priority_preemption or not adder.preempt_to_schedule(
                    req, self.request_retirer
                ):
                    break

            # Prepare and add request
            req.init_next_round_input(self.tree_cache)
            if initial_static_cohort and req.needs_host_load_back():
                return AddReqResult.OTHER
            res = adder.add_one_req(
                req,
                has_chunked_req=True,
                truncation_align_size=self.truncation_align_size,
            )

            if res != AddReqResult.CONTINUE:
                if res == AddReqResult.NO_TOKEN:
                    running_batch.batch_is_full = True
                break

        return res

    def process_dllm_staging_reqs(
        self: Scheduler, adder: PrefillAdder, reqs: List[Req]
    ) -> AddReqResult:
        """Process staging DLLM requests with resource allocation."""
        for req in reqs:
            res = adder.add_dllm_staging_req(req)
            if res == AddReqResult.NO_TOKEN:
                return res

        return AddReqResult.CONTINUE


class DllmManager:
    """Manager for Diffusion LLM request scheduling: `waiting_queue` holds every
    dLLM request until it finishes, the ones a round runs included."""

    def __init__(
        self,
        dllm_config: Optional[DllmConfig],
        abort: Callable[[Req], None],
    ):
        self.dllm_config = dllm_config
        self.waiting_queue = IndexedReqList(ListKind.DLLM, abort=self._abort)
        self._abort_one = abort

    def get_prefill_requests(self) -> List[Req]:
        """Get all prefill requests from waiting queue."""
        return [req for req in self.waiting_queue if req.is_dllm_prefill()]

    def get_decode_requests(self) -> List[Req]:
        """Get all decode requests from waiting queue."""
        return [req for req in self.waiting_queue if not req.is_dllm_prefill()]

    def add_waiting_reqs(self, reqs: List[Req]) -> None:
        """Move requests into the waiting queue, with a redundancy check."""
        assert self.dllm_config is not None, "Diffusion LLM config is not set."

        # Check for duplicate request IDs
        if self._has_duplicate_reqs(reqs):
            raise RuntimeError("Redundant requests detected in dLLM requests.")

        move(reqs, self.waiting_queue)

    def _has_duplicate_reqs(self, reqs: List[Req]) -> bool:
        """Check if any request ID already exists in waiting queue."""
        existing_rids: Set[str] = {r.rid for r in self.waiting_queue}
        return any(req.rid in existing_rids for req in reqs)

    def staged_reqs(self, last_batch: Optional[ScheduleBatch]) -> List[Req]:
        """The requests the last round ran that are still waiting, in its order."""
        if last_batch is None:
            return []
        return [req for req in last_batch.reqs if req in self.waiting_queue]

    def is_empty(self) -> bool:
        if self.dllm_config is None:
            return True
        return len(self.waiting_queue) == 0

    def _abort(self, recv_req: AbortReq) -> None:
        for req in [r for r in self.waiting_queue if recv_req.matches(r.rid)]:
            self._abort_one(req)
