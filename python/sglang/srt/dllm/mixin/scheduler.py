from __future__ import annotations

import logging
from array import array
from functools import partial
from typing import TYPE_CHECKING, Callable, List, Optional, Set

from sglang.srt.dllm.admission import DllmAdmission, block_quota
from sglang.srt.dllm.config import DllmConfig, uses_multi_block_prefill
from sglang.srt.dllm.mixin.req import DllmReqPhase
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch, retract_victim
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

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult


class SchedulerDllmMixin:
    _dllm_last_was_prefill: bool = False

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
        self._dllm_last_was_prefill = False
        self.dllm_manager = DllmManager(
            dllm_config=self.dllm_config,
            abort=self._abort_dllm_req,
        )

    def _abort_dllm_req(self: Scheduler, req: Req) -> None:
        req.dllm_block = None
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
        if self.enable_priority_preemption or running_batch.is_empty():
            running_batch.batch_is_full = False

        # Early exit if batch is full or no requests available
        if self._should_skip_prefill(running_batch=running_batch):
            return None

        running_bs = len(running_batch.reqs)
        self._ack_waiting_health_checks()
        self.waiting_queue.reorder(
            self.schedule_planner.calc_priority(self.waiting_queue)
        )

        # The last round's requests start their next block before the phase
        # budget is sized.
        for req in staged:
            req.init_next_round_input()
        self._fetch_waiting_reqs()

        prefer_prefill = self._should_run_dllm_prefill_first()
        adder = self._create_dllm_prefill_adder(
            running_bs, running_batch=running_batch, is_prefill=prefer_prefill
        )

        # Process batches
        forward_mode = self._process_dllm_batches(
            adder, running_batch=running_batch, prefer_prefill=prefer_prefill
        )

        can_run_list = adder.can_run_list
        if not can_run_list:
            return None

        self._dllm_last_was_prefill = forward_mode == ForwardMode.EXTEND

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
        if result.copy_done is not None:
            result.copy_done.synchronize()

        if batch.is_dllm_prefill or (
            self.dllm_config.requires_separate_context_encoding
            and not batch.forward_mode.is_dllm_extend()
        ):
            # A causal context pass can seed the following denoising block.
            if (
                self.dllm_config.requires_separate_context_encoding
                and result.dllm_algo_state is not None
            ):
                for req, state in zip(batch.reqs, result.dllm_algo_state):
                    req.dllm_algo_state = state
            self.metrics_reporter.report_prefill_stats(
                batch=batch,
                prefill_stats=batch.prefill_stats,
                can_run_cuda_graph=result.can_run_cuda_graph,
                dp_cooperation_info=batch.dp_cooperation_info,
            )
            return

        fdfo_mode = self.dllm_config.first_done_first_out_mode
        blocks = result.dllm_blocks
        assert (
            not fdfo_mode
            or blocks is not None
            or result.accept_length_per_req_cpu is not None
        ), "FDFO dLLM result is missing accept lengths."

        # Unfinished FDFO blocks retain their KV until commit.
        if fdfo_mode or result.next_token_ids:
            block_size = self.dllm_config.block_size
            algo_states = result.dllm_algo_state
            rows = result.next_token_ids
            canvas = (
                blocks is not None
                and self.dllm_config.requires_separate_context_encoding
            )
            if blocks is not None:
                if not canvas:
                    rows = rows.tolist()
                block_done = result.dllm_block_done.tolist()

            self.token_to_kv_pool_allocator.free_group_begin()
            release_ops: List[Callable[[], None]] = []
            stream_reqs = batch.reqs if blocks is None else []
            for idx in range(batch.batch_size()):
                req = batch.reqs[idx]

                if not fdfo_mode:
                    next_token_ids = result.next_token_ids[idx].tolist()
                    new_tokens = len(next_token_ids)
                    if new_tokens == 0:
                        continue

                    req.full_untruncated_fill_ids[
                        req.extend_end - new_tokens : req.extend_end
                    ] = array("q", next_token_ids)
                    self.metrics_reporter.num_generated_tokens += new_tokens

                    req.output_ids.extend(next_token_ids)
                    self.batch_result_processor._maybe_update_reasoning_tokens(
                        req, next_token_ids
                    )
                    req.update_finish_state(new_accepted_len=new_tokens)
                    self._finish_dllm_request_if_needed(req, release_ops)
                    continue

                if canvas and not block_done[idx]:
                    # A pending canvas lives on its block. Its argmax IDs are
                    # only valid for commit, never as the next noisy input.
                    continue
                next_token_ids = rows[idx].tolist() if canvas else rows[idx]
                assert len(next_token_ids) == block_size

                if blocks is not None:
                    if not blocks[idx].consume(req, next_token_ids, block_done[idx]):
                        continue
                    stream_reqs.append(req)
                elif result.accept_length_per_req_cpu[idx] == 0:
                    # Unresolved: keep partial state and KV for the next FDFO round.
                    req.dllm_incomplete_ids = array("q", next_token_ids)
                    req.dllm_algo_state = (
                        algo_states[idx] if algo_states is not None else None
                    )
                    continue

                next_token_ids = req.commit_dllm_block(next_token_ids)
                if not next_token_ids:
                    continue

                self.metrics_reporter.num_generated_tokens += len(next_token_ids)
                req.output_ids.extend(next_token_ids)
                self.batch_result_processor._maybe_update_reasoning_tokens(
                    req, next_token_ids
                )
                req.update_finish_state(new_accepted_len=len(next_token_ids))
                self._finish_dllm_request_if_needed(req, release_ops)

            if stream_reqs:
                stream_then_release(
                    stream=lambda: self.output_streamer.stream_output(
                        stream_reqs, batch.return_logprob
                    ),
                    reqs=stream_reqs,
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
            release_ops.append(
                partial(
                    self.request_retirer.release,
                    req,
                    checkpoint=not self.dllm_config.requires_separate_context_encoding,
                )
            )
            req.time_stats.set_completion_time()

    def _stash_dllm_context(self: Scheduler, req: Req) -> None:
        context_len = req.dllm_block_offset
        block_size = self.dllm_config.block_size
        assert req.extend_end == context_len + block_size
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
        self.stash_chunked_request(req)

    def finish_dllm_forward(self: Scheduler, req: Req) -> None:
        """Commit or discard KV after one scheduler-visible dLLM forward."""
        fdfo_mode = self.dllm_config.first_done_first_out_mode
        if fdfo_mode and req.dllm_incomplete_ids:
            return
        req.dllm_block = None

        if req.is_dllm_prefill():
            self.stash_chunked_request(req)
        elif self.dllm_config.requires_separate_context_encoding:
            self._stash_dllm_context(req)
        else:
            # The row stays with the request between blocks: a later abort
            # releases its KV and tree lock through it.
            self.stash_chunked_request(req)

    def _fetch_waiting_reqs(self: Scheduler):
        # Calculate how many requests can be added to DLLM manager
        max_dllm_capacity = self.dllm_config.max_running_requests - len(
            self.dllm_manager.waiting_queue
        )
        num_requests_to_add = min(max_dllm_capacity, len(self.waiting_queue))

        if num_requests_to_add > 0:
            self.dllm_manager.add_waiting_reqs(self.waiting_queue[:num_requests_to_add])

    def _should_skip_prefill(self: Scheduler, running_batch: ScheduleBatch) -> bool:
        """Check if DLLM prefill should be skipped."""
        # A session match can supply its own row even if the table is full.
        return self.dllm_manager.is_empty() and (
            running_batch.batch_is_full or not self.waiting_queue
        )

    def _create_dllm_prefill_adder(
        self: Scheduler,
        running_bs: int,
        running_batch: ScheduleBatch,
        *,
        is_prefill: Optional[bool] = None,
    ) -> PrefillAdder:
        """Create a prefill adder configured for DLLM scheduling."""
        mixed_tokens = running_bs if self.is_mixed_chunk else 0
        if is_prefill is None:
            is_prefill = bool(self.dllm_manager.get_prefill_requests())
        return PrefillAdder(
            self.page_size,
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            running_batch,
            self.new_token_ratio_tracker.current,
            self.max_prefill_tokens,
            self.chunked_prefill_size,
            mixed_tokens,
            self.priority_scheduling_preemption_threshold,
            prefill_max_requests=get_schedule().prefill_max_requests,
            block_tokens=block_quota(
                self.dllm_config,
                input_tokens=self.max_prefill_tokens - mixed_tokens,
                is_prefill=is_prefill,
            ),
        )

    def _should_run_dllm_prefill_first(self: Scheduler) -> bool:
        prefill_reqs = self.dllm_manager.get_prefill_requests()
        if not prefill_reqs:
            return False
        if (
            uses_multi_block_prefill(self.dllm_config)
            and not self.dllm_config.first_done_first_out_mode
            and self._dllm_last_was_prefill
            and self.dllm_manager.get_decode_requests()
        ):
            return False
        return True

    def _process_dllm_batches(
        self: Scheduler,
        adder: PrefillAdder,
        running_batch: ScheduleBatch,
        *,
        prefer_prefill: Optional[bool] = None,
    ) -> ForwardMode:
        """Process prefill or decode batches for DLLM."""
        admission = DllmAdmission(self.dllm_config, adder)
        prefill_reqs = self.dllm_manager.get_prefill_requests()
        prefill_mode = (
            ForwardMode.EXTEND
            if (
                self.dllm_config.requires_separate_context_encoding
                or uses_multi_block_prefill(self.dllm_config)
            )
            else ForwardMode.DLLM_EXTEND
        )
        if prefer_prefill is None:
            prefer_prefill = bool(prefill_reqs)
        if prefer_prefill and prefill_reqs:
            if self.dllm_config.requires_separate_context_encoding:
                adder.remaining_mm_patches = get_schedule().max_prefill_mm_patch_tokens
            self._process_batch_by_phase(
                admission,
                prefill_reqs,
                DllmReqPhase.STAGING_PREFILL,
                DllmReqPhase.INCOMING_PREFILL,
                running_batch=running_batch,
            )
            if adder.can_run_list:
                return prefill_mode

            adder.remaining_mm_patches = None  # Decode runs without the vision encoder.
            # Cap a decode fallback to the single-block decode quota.
            decode_quota = block_quota(
                self.dllm_config,
                input_tokens=adder.rem_input_tokens,
                is_prefill=False,
            )
            if adder.rem_block_tokens is not None:
                adder.rem_block_tokens = min(adder.rem_block_tokens, decode_quota)

            if not self.dllm_manager.get_prefill_requests():
                # Prefix cache hits reclassified all prefill candidates to decode.
                if running_batch.is_empty():
                    running_batch.batch_is_full = False
                self._process_batch_by_phase(
                    admission,
                    self.dllm_manager.get_decode_requests(),
                    DllmReqPhase.STAGING_DECODE,
                    DllmReqPhase.INCOMING_DECODE,
                    running_batch=running_batch,
                )
            else:
                # A blocked prefill may need KV held by a decode, even between
                # denoising blocks. A retained canvas can also run with no free KV.
                holders = [
                    req
                    for req in self.dllm_manager.get_decode_requests()
                    if req.dllm_phase == DllmReqPhase.STAGING_DECODE and req.kv.holds_kv
                ]
                admission.add_staged_reqs(holders)
        else:
            decode_quota = block_quota(
                self.dllm_config,
                input_tokens=adder.rem_input_tokens,
                is_prefill=False,
            )
            if adder.rem_block_tokens is not None:
                adder.rem_block_tokens = min(adder.rem_block_tokens, decode_quota)
            self._process_batch_by_phase(
                admission,
                self.dllm_manager.get_decode_requests(),
                DllmReqPhase.STAGING_DECODE,
                DllmReqPhase.INCOMING_DECODE,
                running_batch=running_batch,
            )
            if not adder.can_run_list and prefill_reqs:
                if running_batch.is_empty():
                    running_batch.batch_is_full = False
                adder.rem_block_tokens = block_quota(
                    self.dllm_config,
                    input_tokens=adder.rem_input_tokens,
                    is_prefill=True,
                )
                self._process_batch_by_phase(
                    admission,
                    prefill_reqs,
                    DllmReqPhase.STAGING_PREFILL,
                    DllmReqPhase.INCOMING_PREFILL,
                    running_batch=running_batch,
                )
                if adder.can_run_list:
                    return prefill_mode
        if (
            not adder.can_run_list
            and running_batch.is_empty()
            and admission.blocked_on_kv
            and not adder.memory_budget.block_release_pending()
        ):
            self._retract_stalled_dllm_request()
        return ForwardMode.DLLM_EXTEND

    def _retract_stalled_dllm_request(self: Scheduler) -> None:
        """Free one row only when no outstanding work can make progress."""
        holders = self.dllm_manager.active_holders()
        if not holders or any(
            req.inflight_steps or req.dllm_block is not None for req in holders
        ):
            return
        if len(holders) == 1:
            # Replaying the only live row would reproduce the same shortfall.
            logger.warning("dLLM KV stall. The only active request cannot advance.")
            self._abort_unavailable(
                holders[0], message="No pending work can free the next dLLM block."
            )
            return

        # Only ordinary requests are eligible for stall recovery by replay.
        for victim in reversed(holders):
            if not self.tree_cache.is_session_owned(victim):
                break
        else:
            logger.warning("dLLM KV stall. All active rows belong to sessions.")
            self._abort_unavailable(
                holders[-1], message="No dLLM session can allocate its next KV block."
            )
            return

        # A resumable victim stays in the dLLM queue with its committed output.
        if retract_victim(
            victim, request_retirer=self.request_retirer, evict_for_req_count=1
        ):
            self.metrics_reporter.record_retractions([victim])
            logger.warning(
                "dLLM KV stall. Retracted one of %d active requests.", len(holders)
            )
        else:
            self.metrics_reporter.record_retractions([], aborted=[victim])
            logger.warning("dLLM KV stall. The retracted request cannot resume.")
            self.request_retirer.abort_retracted(victim, reason=victim.to_finish)

    def _process_batch_by_phase(
        self,
        admission: DllmAdmission,
        batch: List[Req],
        staging_phase: DllmReqPhase,
        incoming_phase: DllmReqPhase,
        running_batch: ScheduleBatch,
    ) -> None:
        """Process a batch, separating staging and incoming requests."""
        staging_reqs = [req for req in batch if req.dllm_phase == staging_phase]
        if staging_reqs:
            staging_result = admission.add_staged_reqs(staging_reqs)
            if staging_result != AddReqResult.CONTINUE:
                return

        incoming_reqs = [req for req in batch if req.dllm_phase == incoming_phase]
        if not incoming_reqs:
            return
        # Restore the reservation before a fallback decode spends it.
        adder = admission.adder
        blocks = self.dllm_manager.pending_decode_blocks(adder.can_run_list)
        with adder.memory_budget.reserve_decode_blocks(
            count=blocks, block_size=self.dllm_config.block_size
        ):
            self.process_dllm_incoming_reqs(
                admission, incoming_reqs, running_batch=running_batch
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
            is_dllm_prefill=(
                forward_mode == ForwardMode.EXTEND
                and not self.dllm_config.requires_separate_context_encoding
            ),
            device=self.device,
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
        admission: DllmAdmission,
        reqs: List[Req],
        running_batch: ScheduleBatch,
    ) -> AddReqResult:
        """Process incoming DLLM requests with resource allocation and preemption."""
        adder = admission.adder
        unschedulable = None
        with self.tree_cache.prefill_scan(
            adder.memory_budget, num_candidates=len(reqs)
        ) as scan:
            for req in reqs:
                with scan.match(req) as scope:
                    if (
                        req.is_dllm_prefill()
                        and uses_multi_block_prefill(req.dllm_config)
                        and not req.next_dllm_step().is_prefill
                    ):
                        # Prefix cache hits already cover all full pure-prefill
                        # blocks, so leave this request for the decode phase.
                        req.dllm_phase = DllmReqPhase.INCOMING_DECODE
                        continue

                    held = sum(r.kv.holds_kv for r in adder.can_run_list)
                    if len(adder.can_run_list) >= self.get_num_allocatable_reqs(
                        len(running_batch.reqs),
                        num_held_rows=held + int(req.kv.holds_kv),
                    ):
                        running_batch.batch_is_full = True
                    if running_batch.batch_is_full and (
                        not self.enable_priority_preemption
                        or not adder.preempt_to_schedule(req, self.request_retirer)
                    ):
                        if self._only_parked_dllm_rows(adder, running_batch):
                            unschedulable = (
                                req,
                                "No pending work can free a request row for this dLLM request.",
                            )
                        break

                    outcome = admission.add_incoming(
                        req,
                        truncation_align_size=self.truncation_align_size,
                        match=scope,
                    )
                    if outcome.admitted:
                        req.determine_dllm_phase()
                    elif outcome.scan_verdict == AddReqResult.UNSCHEDULABLE or (
                        outcome.scan_verdict == AddReqResult.NO_TOKEN
                        and self._only_parked_dllm_rows(adder, running_batch)
                    ):
                        unschedulable = (
                            req,
                            "No pending work can free enough KV memory for this dLLM request.",
                        )
                        break
                    if outcome.scan_verdict == AddReqResult.NO_TOKEN:
                        running_batch.batch_is_full = True
                    if outcome.scan_verdict != AddReqResult.CONTINUE:
                        return outcome.scan_verdict

        if unschedulable is not None:
            # Roll back the provisional match before retiring the request.
            req, message = unschedulable
            logger.warning("%s", message)
            self._abort_unavailable(req, message=message)
            return AddReqResult.UNSCHEDULABLE
        return AddReqResult.CONTINUE

    def _only_parked_dllm_rows(
        self: Scheduler, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> bool:
        """Parked sessions keep their rows until a later turn or close."""
        return (
            not adder.can_run_list
            and running_batch.is_empty()
            and any(kv.holds_kv for kv in self.tree_cache.session_records().values())
            and not self.dllm_manager.active_holders()
            and not adder.memory_budget.block_release_pending()
        )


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
        """Skip blocks awaiting handoff or a potentially final result."""
        return [
            req
            for req in self.waiting_queue
            if not req.is_dllm_prefill()
            and (req.dllm_block is None or req.dllm_block.can_launch(req))
        ]

    def active_holders(self) -> List[Req]:
        # A rejected match can borrow a parked session row without activating it.
        return [
            req
            for req in self.waiting_queue
            if req.dllm_initialized and req.kv.holds_kv
        ]

    def pending_decode_blocks(self, scheduled: List[Req]) -> int:
        """Protect surviving holders from a retry taking their next block."""
        if not any(req.is_retracted for req in self.waiting_queue):
            return 0
        selected = set(scheduled)
        return sum(
            1
            for req in self.waiting_queue
            if req.dllm_initialized
            and req.kv.holds_kv
            and req not in selected
            and not req.dllm_incomplete_ids
        )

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
        """Return rows that need a KV handoff and input preparation."""
        if get_schedule().launches_before_result:
            # A refresh may finish after its batch has left last_batch.
            return [
                req
                for req in self.waiting_queue
                if req.dllm_block is not None and req.dllm_block.done
            ]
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
