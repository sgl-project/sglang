from __future__ import annotations

import logging
import signal
import time
from http import HTTPStatus
from typing import TYPE_CHECKING, Callable, Optional

import psutil

from sglang.srt.elastic_ep.elastic_ep import (
    ElasticEPStateManager,
    mask_inactive_ep_peers,
    rebalance_after_rank_fault,
)
from sglang.srt.elastic_ep.topology import (
    attn_replica_size,
    physical_ep_rank_to_dp_rank,
)
from sglang.srt.fault_tolerance.constants import (
    FT_OPERATION_PAUSE,
    FT_OPERATION_RETRY,
    FT_OPERATION_RETRY_PREPARE,
    FT_OPERATION_SCALE_DOWN,
    FT_OPERATION_SCALE_DOWN_PREPARE,
)
from sglang.srt.fault_tolerance.utils import get_ft_strategy
from sglang.srt.managers.io_struct import (
    AbortReq,
    FaultToleranceCommandReqInput,
    FaultToleranceCommandReqOutput,
    FaultToleranceRankFaultOutput,
)
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.kv.alloc.forward_steps import ForwardLaunch, forward_steps_of
from sglang.srt.runtime_context import get_exec, get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


class FaultTolerancePause(Exception):
    """Interrupt scheduling before launching the next forward."""


def notify_node_main_process_failure() -> None:
    """Notify the current Scheduler's node main process to clean up locally."""
    dpc_process = psutil.Process().parent()
    node_main_process = dpc_process.parent() if dpc_process is not None else None
    if node_main_process is None:
        raise RuntimeError("Node main process not found")
    node_main_process.send_signal(signal.SIGQUIT)


def _ft_dp_rank() -> int:
    return physical_ep_rank_to_dp_rank(
        get_parallel().launch_world_rank, attn_replica_size()
    )


class SchedulerFaultToleranceMixin:
    def init_fault_tolerance(self: Scheduler) -> None:
        self._ft_pause_deadline: Optional[float] = None
        self._ft_pause_vote: Optional[bool] = None
        if get_ft_strategy() == "pause":
            self._ft_pause_vote = False

    def _ft_pause_vote_callbacks(self) -> dict:
        if self._ft_pause_vote is None:
            return {}

        def on_vote(word):
            voted = word.local if word.words is None else word.words.any()
            if voted:
                raise FaultTolerancePause()

        return dict(
            get_extension_word=lambda batch: int(self._ft_pause_vote),
            on_extension_word=on_vote,
        )

    def _run_event_loop_fault_tolerance(
        self: Scheduler, dispatch: Callable[[Scheduler], None]
    ) -> None:
        while True:
            try:
                dispatch(self)
                return
            except Exception as exc:
                if not isinstance(exc, FaultTolerancePause):
                    logger.exception("FT scheduler failure")
                if get_exec().features.fault_tolerance_on_error_strategy == "continue":
                    self._ft_abort_requests()
                    self._ft_discard_steps()
                    self.ipc_channels.send_to_tokenizer.send_output(
                        FaultToleranceRankFaultOutput(
                            rank=_ft_dp_rank(), message=type(exc).__name__
                        )
                    )
                    continue
                self._ft_pause(exc)

    def _ft_pause(self: Scheduler, exc: Exception) -> None:
        send = self.ipc_channels.send_to_tokenizer.send_output
        rank = _ft_dp_rank()
        active = isinstance(exc, FaultTolerancePause)
        self._ft_pause_vote = False
        if active:
            self.device_module.synchronize()
        else:
            send(FaultToleranceRankFaultOutput(rank=rank, diagnosing=True))
        self._ft_abort_requests()
        self.pause_state.pause()
        self._ft_pause_deadline = (
            time.monotonic() + get_exec().features.fault_tolerance_pause_timeout
        )

        mask = None
        if (
            not active
            and get_exec().moe.moe_a2a_backend == "mooncake"
            and get_exec().moe.elastic_ep_backend == "mooncake"
        ):
            state = ElasticEPStateManager.instance()
            active_ranks = state.active_ranks[: state.effective_ep_size]
            mask = (~active_ranks.bool()).int().tolist()
        send(
            FaultToleranceRankFaultOutput(
                rank=rank, message=type(exc).__name__, mask=mask
            )
        )

    def _ft_abort_requests(self: Scheduler) -> None:
        # Each live request has one owner, even when several steps reference it.
        # Snapshot before release mutates the lists and before intake resumes.
        requests = [
            req
            for queue in self.request_lists().values()
            for req in queue
            if not req.finished()
        ]

        # The failed forward may not have returned a result or installed its
        # usual write-after-read barrier.
        if self.schedule_stream is not self.forward_stream:
            self.schedule_stream.wait_stream(self.forward_stream)
        self.grammar_manager.grammar_queue.abort(AbortReq(abort_all=True))
        for req in requests:
            reason = FINISH_ABORT(
                message="Request discarded during fault tolerance recovery.",
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                err_type="SchedulerFault",
            )
            self.request_retirer.abort(
                req, reason=reason, finished_reason=reason.to_json()
            )

        self.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
        self._pending_chunked_abort_req = None
        self._pending_chunked_abort_reason = None
        logger.warning("FT aborted %d unfinished request(s)", len(requests))

    def _ft_discard_steps(self: Scheduler) -> None:
        # A paused engine reports the fault before waiting for any old GPU work.
        # Retire the steps in launch order without committing their tokens.
        while self.inflight_steps:
            step = self.inflight_steps.popleft()
            if step.result.copy_done is not None:
                step.result.copy_done.synchronize()
            self._on_step_processed(step.batch, step.result)

        # run_batch can record the current forward before its result is queued.
        # After retiring the older steps, only that forward can remain.
        steps = forward_steps_of(self.token_to_kv_pool_allocator)
        if steps is not None and (pending := steps.pending_key()) is not None:
            seq, event = pending
            if event is not None:
                event.synchronize()
            steps.forward_processed(ForwardLaunch(seq))

        # A launch that raised before returning has no queued result.
        if self.cur_batch_for_debug is not None:
            for req in self.cur_batch_for_debug.launched_reqs or ():
                req.inflight_steps = 0
        self.cur_batch_for_debug = None
        self.last_batch = None

    def handle_fault_tolerance_command(
        self: Scheduler, recv_req: FaultToleranceCommandReqInput
    ) -> Optional[FaultToleranceCommandReqOutput]:
        rank = _ft_dp_rank()
        if rank not in recv_req.target_ranks:
            return None

        command = recv_req.command
        if command == FT_OPERATION_PAUSE:
            self._ft_request_pause()
            return None

        error = None
        if command in (FT_OPERATION_RETRY_PREPARE, FT_OPERATION_SCALE_DOWN_PREPARE):
            error = self._ft_prepare_recovery(recv_req)
        elif not self._ft_execute_recovery(command):
            return None

        parallel = get_parallel()
        if parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0:
            return FaultToleranceCommandReqOutput(
                request_id=recv_req.request_id, command=command, rank=rank, error=error
            )
        return None

    def _ft_request_pause(self: Scheduler) -> None:
        if self._ft_pause_deadline is not None:
            return
        if self.require_mlp_sync and not self.pause_state.paused:
            self._ft_pause_vote = True
        else:
            self._ft_pause(FaultTolerancePause())

    def _ft_prepare_recovery(
        self: Scheduler, req: FaultToleranceCommandReqInput
    ) -> Optional[str]:
        if not self.pause_state.paused:
            return f"{req.command}_requires_paused"
        if req.command == FT_OPERATION_SCALE_DOWN_PREPARE:
            assert req.active_mask is not None
        try:
            if req.command == FT_OPERATION_RETRY_PREPARE:
                self._ft_discard_steps()
            self.tp_worker.model_runner.update_fault_tolerance_active_ranks(
                req.active_mask
            )
        except RuntimeError as exc:
            logger.exception("FT %s failed", req.command)
            return f"{req.command}_failed: {exc}"
        return None

    def _ft_execute_recovery(self: Scheduler, command: str) -> bool:
        if command == FT_OPERATION_SCALE_DOWN:
            if not self.pause_state.paused:
                return False
            rebalance_after_rank_fault(
                eplb_manager=self.tp_worker.model_runner.eplb_manager
            )
            mask_inactive_ep_peers()
            if self._ft_pause_deadline is not None:
                self._ft_discard_steps()
        elif command != FT_OPERATION_RETRY:
            logger.warning("FT unknown command: %s", command)
            return False

        self.pause_state.resume()
        self._ft_pause_deadline = None
        return True

    def _check_ft_pause_deadline(self: Scheduler) -> None:
        deadline = self._ft_pause_deadline
        if deadline is None or time.monotonic() < deadline:
            return
        self._ft_pause_deadline = None
        logger.error(
            "Fault tolerance pause unattended: timeout_sec=%s dp_rank=%s",
            get_exec().features.fault_tolerance_pause_timeout,
            get_parallel().dp_rank,
        )
        notify_node_main_process_failure()
